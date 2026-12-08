"""Persistent Windows scheduler for the frozen GraphCR confirmation."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
import os
import subprocess
import sys
from time import sleep, time

import psutil

from run_confirmation import (DEV, GIB, HERE, OUT, ROOT, complete, exclusive,
                              frozen_environment, load, manifest, save)

MAX_WORKERS = 12
RESERVE_GIB = 1.75
SAMPLE_SECONDS = 1


def sample(entry):
    process = entry["process"]
    # Windows venv launchers can wait on the real Python worker in a child process.
    prior = entry.get("sampled_processes", {})
    tree = {p.pid: prior.get(p.pid, p) for p in [process, *process.children(recursive=True)]}
    entry["sampled_processes"] = tree
    rss = peak = commit = cpu = 0
    for member in tree.values():
        try:
            memory = member.memory_info()
            cpu += member.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        rss += memory.rss
        peak += getattr(memory, "peak_wset", memory.rss)
        commit += getattr(memory, "peak_pagefile", 0)
    entry["rss_gib"] = rss / GIB
    entry["peak_rss_gib"] = max(entry.get("peak_rss_gib", 0),
                                peak / GIB)
    entry["peak_pagefile_commit_gib"] = max(entry.get("peak_pagefile_commit_gib", 0), commit / GIB)
    entry["cpu_percent_one_logical_cpu"] = cpu
    entry["process_tree_pids"] = list(tree)
    stage_path = OUT / "worker_state" / f"{entry['id']}.json"
    try:
        stage = load(stage_path)
        if stage["pid"] in tree:
            entry["stage"] = stage["stage"]
    except FileNotFoundError:
        pass


def launch(job):
    job_id = job["id"]
    path = OUT / "logs" / f"{job_id}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(f"\nLaunching {job_id} at {time():.1f}\n")
        log.flush()
        child = subprocess.Popen([sys.executable, "-u", str(HERE / "run_confirmation.py"),
                                  "--worker", job_id], cwd=ROOT, env=frozen_environment(),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    process = psutil.Process(child.pid)
    return {"id": job_id, "pid": child.pid, "started_epoch": time(), "process": process,
            "child": child, "stage": "starting", "rss_gib": 0, "peak_rss_gib": 0}


def adopt(jobs):
    matches = defaultdict(list)
    script = os.path.normcase(str(HERE / "run_confirmation.py"))
    for proc in psutil.process_iter(["cmdline", "create_time", "ppid"]):
        args = proc.info["cmdline"] or []
        for index, item in enumerate(args[:-2]):
            if os.path.normcase(item) == script and args[index + 1] == "--worker" and args[index + 2] in jobs:
                job_id = args[index + 2]
                matches[job_id].append(proc)
    active = {}
    for job_id, processes in matches.items():
        pids = {p.pid for p in processes}
        roots = [p for p in processes if p.info["ppid"] not in pids]
        if len(roots) != 1:
            raise RuntimeError(f"Multiple live workers for {job_id}")
        proc = roots[0]
        active[job_id] = {"id": job_id, "pid": proc.pid, "started_epoch": proc.info["create_time"],
                          "process": proc, "child": None, "stage": "adopted",
                          "rss_gib": 0, "peak_rss_gib": 0}
    return active


def alive(entry):
    child = entry["child"]
    return child.poll() is None if child else entry["process"].is_running()


def public(entry):
    return {k: v for k, v in entry.items() if k not in ("process", "child", "sampled_processes")}


def ordered(jobs, duration):
    # Admit a long C0 first, then alternate long C0 and short configurations.
    heavy = sorted((j for j in jobs if j["dataset"] == "dexter_c0"),
                   key=lambda j: -duration(j))
    light = sorted((j for j in jobs if j["dataset"] != "dexter_c0"),
                   key=lambda j: duration(j))
    while heavy or light:
        if heavy:
            yield heavy.pop(0)
        if light:
            yield light.pop(0)


def estimate(queued, active, duration, jobs, free_gib, estimate_gib, cpu_limit):
    if not queued and not active:
        return 0
    # Simulate rolling admissions at the current physical-memory envelope.
    runs = [(max(1, duration(jobs[key]) - (time() - value["started_epoch"])),
             max(value.get("rss_gib", 0), estimate_gib(jobs[key]))) for key, value in active.items()]
    capacity = free_gib - RESERVE_GIB + sum(v.get("rss_gib", 0) for v in active.values())
    pending = list(queued)
    elapsed = 0
    while pending or runs:
        for job in pending[:]:
            memory = estimate_gib(job)
            if len(runs) < cpu_limit and memory <= capacity - sum(r[1] for r in runs):
                runs.append((elapsed + duration(job), memory))
                pending.remove(job)
        if not runs:
            return None
        elapsed = min(t for t, _ in runs)
        runs = [r for r in runs if r[0] > elapsed]
    return round(elapsed)


def loop(frozen, retry):
    jobs = {j["id"]: j for j in frozen["jobs"]}
    progress = OUT / "progress.json"
    previous = load(progress) if progress.exists() else {}
    completed = {}
    failed = {} if retry else previous.get("failed", {})
    observations = previous.get("worker_history", {})
    historical = {dataset: float(peak) for dataset, peak in
                  load(ROOT / "results/benchmarks/local_worker_benchmark.json")["per_dataset_peak_worker_gb"].items()}
    historical_times = {(j["dataset"], j["threshold"]):
                        load(DEV / "raw" / f"{j['id']}.json")["runtime_seconds"]
                        for j in load(DEV / "manifest.json")}
    active = adopt(jobs)
    started = time()
    cpu_limit = min(MAX_WORKERS, len(psutil.Process().cpu_affinity()))
    psutil.cpu_percent()
    for key, job in jobs.items():
        try:
            if complete(job):
                completed[key] = True
                failed.pop(key, None)
        except (FileNotFoundError, ValueError, KeyError) as error:
            failed[key] = {"error": str(error), "kind": "invalid_checkpoint", "at_epoch": time()}
    while True:
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory()
        swap = psutil.swap_memory()
        for key, entry in list(active.items()):
            try:
                if alive(entry):
                    sample(entry)
                    continue
            except psutil.NoSuchProcess:
                pass
            # Persist the measured high-water mark even when a worker fails late.
            observations[key] = public(entry)
            observations[key]["elapsed_seconds"] = time() - entry["started_epoch"]
            del active[key]
            try:
                if complete(jobs[key]):
                    completed[key] = True
                    failed.pop(key, None)
                    continue
            except (FileNotFoundError, ValueError, KeyError) as error:
                failed[key] = {"error": str(error), "kind": "invalid_checkpoint", "at_epoch": time()}
                continue
            failed[key] = {"exit_code": entry["child"].poll() if entry["child"] else None,
                           "at_epoch": time(), "log": f"logs/{key}.log", "last_stage": entry["stage"]}

        peaks = defaultdict(list)
        durations = defaultdict(list)
        for key, entry in {**observations, **active}.items():
            job = jobs[key]
            peaks[job["dataset"]].append(entry.get("peak_rss_gib", 0))
            if key in completed and "elapsed_seconds" in entry:
                durations[job["dataset"], job["threshold"]].append(entry["elapsed_seconds"])

        def estimate_gib(job):
            dataset = job["dataset"]
            return max([historical[dataset], *peaks[dataset]]) * 1.20 + 0.10

        def duration(job):
            identity = job["dataset"], job["threshold"]
            return median(durations[identity]) if durations[identity] else historical_times[identity]

        queued = list(ordered([j for key, j in jobs.items()
                               if key not in active and key not in completed and key not in failed], duration))
        available = ram.available / GIB
        projected = sum(max(0.0, estimate_gib(jobs[key]) - entry["rss_gib"])
                        for key, entry in active.items())
        capacity = max(0.0, available - RESERVE_GIB - projected)
        disk_free = psutil.disk_usage(str(OUT)).free / GIB
        blocked_by_cpu = cpu >= 97 and bool(active)
        for job in queued[:]:
            memory = estimate_gib(job)
            if len(active) >= cpu_limit or blocked_by_cpu or disk_free < 2.0:
                break
            if memory > capacity:
                continue
            try:
                active[job["id"]] = launch(job)
            except (OSError, psutil.Error) as error:
                failed[job["id"]] = {"error": str(error), "kind": "launch_failed", "at_epoch": time()}
            else:
                capacity -= memory
            queued.remove(job)

        dataset_times = {}
        for dataset in historical:
            seconds = [v["elapsed_seconds"] for key, v in observations.items()
                       if key in completed and jobs[key]["dataset"] == dataset]
            dataset_times[dataset] = {"completed_measured": len(seconds),
                                      "summed_worker_seconds": sum(seconds),
                                      "median_seconds": median(seconds) if seconds else None}
        state = {"status": ("running" if active or queued else "incomplete" if failed else "analyzing"),
                 "scheduler_pid": os.getpid(), "scheduler_started_epoch": started,
                 "campaign_first_started_epoch": previous.get("campaign_first_started_epoch", started),
                 "updated_epoch": time(), "total_experiments": len(jobs), "completed": sorted(completed),
                 "running": [public(e) for e in active.values()],
                 "queued": [j["id"] for j in queued], "failed": failed.copy(),
                 "active_worker_count": len(active), "max_workers": MAX_WORKERS, "cpu_slot_limit": cpu_limit,
                 "cpu_percent": cpu, "available_physical_ram_gib": available, "reserve_gib": RESERVE_GIB,
                 "system_pagefile_used_gib": swap.used / GIB, "artifact_drive_free_gib": disk_free,
                 "uncommitted_worker_memory_gib": capacity,
                 "dataset_worker_peak_estimates_gib": {
                     dataset: estimate_gib({"dataset": dataset}) for dataset in historical},
                 "dataset_times": dataset_times, "worker_history": observations,
                 "estimated_remaining_wall_seconds": estimate(queued, active, duration, jobs, available,
                                                             estimate_gib, cpu_limit),
                 "eta_basis": "observed or seed-31 runtimes at current memory; excludes failed jobs"}
        save(progress, state)
        if not queued and not active:
            from confirmation_analysis import analyze

            try:
                analyze(partial=bool(failed))
            except Exception:
                save(progress, {**state, "status": "analysis_failed"})
                raise
            state.update(status="incomplete" if failed else "completed", finished_epoch=time())
            save(progress, state)
            return int(bool(failed))
        sleep(SAMPLE_SECONDS)


def schedule(retry=False):
    with exclusive(OUT / "campaign.lock"):
        frozen = load(OUT / "manifest.json")
        if manifest() != frozen:
            raise RuntimeError("Manifest or frozen implementation changed")
        print(f"Scheduler PID {os.getpid()} | Jobs {len(frozen['jobs'])} | Maximum {MAX_WORKERS}", flush=True)
        return loop(frozen, retry)
