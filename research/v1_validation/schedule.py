"""Dependency-aware supervisor for frozen V1 validation workers."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


GIB = 1024 ** 3
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT", "GRAPHCR_INNER_JOBS"
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def digest(path):
    with path.open("rb") as file:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_manifest(path):
    config = read(path)
    jobs = {}
    for job in config["jobs"]:
        ident = job["id"]
        if not ident or Path(ident).name != ident or ident in {".", ".."} or ident in jobs:
            raise ValueError(f"Invalid or duplicate job ID: {ident}")
        if not job["args"] or min(job["peak_gib"], job["estimated_seconds"]) <= 0:
            raise ValueError(f"Invalid worker arguments or resource estimate: {ident}")
        if job["output_kind"] not in {"file", "directory"}:
            raise ValueError(f"Unsupported output kind: {ident}")
        jobs[ident] = job
    unresolved = {ident: set(job.get("depends_on", [])) for ident, job in jobs.items()}
    while unresolved:
        ready = {ident for ident, dependencies in unresolved.items() if not dependencies}
        if not ready:
            raise ValueError(f"Unknown or cyclic job dependencies: {unresolved}")
        unresolved = {ident: dependencies - ready for ident, dependencies in unresolved.items()
                      if ident not in ready}
    return jobs


def output_digests(path, kind):
    if kind == "file":
        return {path.name: digest(path)} if path.is_file() and path.stat().st_size else {}
    return {item.relative_to(path).as_posix(): digest(item)
            for item in sorted(path.rglob("*")) if item.is_file() and item.stat().st_size}


def valid_receipt(folder, commit, spec_hash, job):
    receipt = folder / "receipt.json"
    if not receipt.is_file():
        return False
    result = read(receipt)
    if result["commit"] != commit or result["manifest_sha256"] != spec_hash:
        raise ValueError(f"Existing result provenance differs for {job['id']}")
    path = folder / ("result.json" if job["output_kind"] == "file" else "results")
    current = output_digests(path, job["output_kind"])
    if not current or current != result["outputs"]:
        raise ValueError(f"Checkpoint digest mismatch for {job['id']}")
    return True


def tree_rss(pid):
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    memory = 0
    for process in processes:
        try:
            memory += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return memory


def eligible(jobs, pending, running, done, available, pressure, workers):
    free = available - sum(max(0, pressure[jobs[key]["group"]] - value["rss_bytes"])
                           for key, value in running.items())
    if any(jobs[key].get("exclusive", False) for key in running):
        return
    slots = workers - len(running)
    candidates = [key for key in pending if set(jobs[key].get("depends_on", [])) <= done]
    # Run matched timing jobs in isolation, with an admission barrier while other tasks drain.
    exclusive = [key for key in candidates if jobs[key].get("exclusive", False)]
    if exclusive:
        if running:
            return
        candidates = exclusive
        slots = 1
    for ident in sorted(candidates, key=lambda k: (-jobs[k]["estimated_seconds"], k)):
        required = pressure[jobs[ident]["group"]]
        if slots > 0 and free >= required:
            slots -= 1
            free -= required
            yield ident


def schedule(options):
    root = Path(__file__).resolve().parents[2]
    manifest = options.manifest.resolve()
    spec_hash = digest(manifest)
    jobs = read_manifest(manifest)
    out = options.out.resolve()
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip()
    if actual != options.commit:
        raise ValueError(f"Source checkout differs from intended remote commit: {actual}")
    if not jobs:
        raise ValueError("Cannot start a paid campaign with an empty manifest")

    state = out / "attempts.json"
    attempts = read(state) if state.is_file() else {}
    pressure = {}
    for job in jobs.values():
        group = job["group"]
        pressure[group] = max(pressure.get(group, 0), int(job["peak_gib"] * GIB))
        if not math.isfinite(job["estimated_seconds"]):
            raise ValueError(f"Invalid estimate for {job['id']}")
    verified = {key for key, job in jobs.items() if valid_receipt(out / key, actual, spec_hash, job)}
    failed = {}
    pending = set(jobs) - verified
    running = {}
    timings = {}
    estimate = {key: job["estimated_seconds"] for key, job in jobs.items()}
    max_workers = min(12, options.workers, len(psutil.Process().cpu_affinity()))
    current_stop = False

    def stop_admission(*_):
        nonlocal current_stop
        current_stop = True

    signal.signal(signal.SIGTERM, stop_admission)
    signal.signal(signal.SIGINT, stop_admission)
    env = dict(os.environ, PYTHONHASHSEED="0", GRAPHCR_ARTIFACT_ROOT=str(options.artifact_root))
    env.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    psutil.cpu_percent()
    while True:
        now = time.time()
        for key, worker in list(running.items()):
            process = worker["process"]
            rss = tree_rss(process.pid)
            worker["rss_bytes"] = rss
            worker["peak_bytes"] = max(worker["peak_bytes"], rss)
            group = jobs[key]["group"]
            pressure[group] = max(pressure[group], math.ceil(worker["peak_bytes"] * 1.25))
            status = process.poll()
            if status is None:
                continue
            del running[key]
            produced = output_digests(worker["output"], jobs[key]["output_kind"]) if status == 0 else {}
            elapsed = now - worker["start"]
            if produced:
                save(out / key / "receipt.json", {
                    "job": key, "commit": actual, "manifest_sha256": spec_hash,
                    "inputs": jobs[key].get("inputs", {}), "outputs": produced,
                    "attempt": attempts[key], "elapsed_seconds": elapsed,
                    "peak_sampled_rss_bytes": worker["peak_bytes"],
                    "exit_code": status,
                })
                timings.setdefault(group, []).append(elapsed)
                for queued in pending:
                    if jobs[queued]["group"] == group:
                        estimate[queued] = sum(timings[group]) / len(timings[group])
                verified.add(key)
            elif attempts[key] < options.max_attempts:
                pending.add(key)
            else:
                failed[key] = f"Exit {status} or missing outputs. See attempt logs."

        for key in list(pending):
            if set(jobs[key].get("depends_on", [])) & failed.keys():
                failed[key] = "A dependency failed"
                pending.remove(key)
            elif attempts.get(key, 0) >= options.max_attempts:
                failed[key] = "Retry budget exhausted. See attempt logs."
                pending.remove(key)

        reserve = psutil.virtual_memory().available
        admitting = not current_stop and now < options.deadline - options.finalization_reserve
        if admitting:
            for key in eligible(jobs, pending, running, verified, reserve - options.reserve_gib * GIB,
                                pressure, max_workers):
                folder = out / key
                folder.mkdir(parents=True, exist_ok=True)
                attempts[key] = attempts.get(key, 0) + 1
                save(state, attempts)
                output = folder / ("result.json" if jobs[key]["output_kind"] == "file" else "results")
                if output.exists():
                    output.replace(folder / (f"partial-{attempts[key] - 1}-" + output.name))
                arguments = [arg.replace("{output}", str(output)).replace("{out_root}", str(out))
                             .replace("{artifact_root}", str(options.artifact_root))
                             for arg in jobs[key]["args"]]
                with (folder / f"attempt-{attempts[key]}.log").open("x", encoding="utf-8") as log:
                    proc = subprocess.Popen([sys.executable, "-B", "-u", *arguments], cwd=root,
                                            stdout=log, stderr=subprocess.STDOUT, env=env)
                running[key] = {"process": proc, "start": now, "rss_bytes": 0,
                                "peak_bytes": 0, "output": output}
                pending.remove(key)

        remaining = [max(0, estimate[key] - (now - worker["start"])) for key, worker in running.items()]
        remaining.extend(estimate[key] for key in pending)
        eta = max(max(remaining, default=0), sum(remaining) / max_workers)
        status = "running"
        if not running:
            if not pending:
                status = "partial" if failed else "complete"
            elif not admitting:
                status = "deadline_drain"
            elif now - options.started_at > 30 and not any(
                    pressure[jobs[key]["group"]] <= reserve - options.reserve_gib * GIB
                    and set(jobs[key].get("depends_on", [])) <= verified for key in pending):
                status = "no_runnable_job"
        save(out / "progress.json", {
            "phase": status, "updated_utc": datetime.now(timezone.utc).isoformat(),
            "compute_ceiling_usd": options.budget, "deadline_epoch": options.deadline,
            "planned_jobs": len(jobs), "completed_jobs": len(verified),
            "completed_by_stream": dict(Counter(jobs[key]["stream"] for key in verified)),
            "running": {key: {"pid": val["process"].pid, "rss_bytes": val["rss_bytes"],
                              "peak_bytes": val["peak_bytes"], "elapsed": now - val["start"]}
                        for key, val in running.items()},
            "queued": sorted(pending), "failed": failed, "completed": sorted(verified),
            "cpu_percent": psutil.cpu_percent(), "available_ram_bytes": reserve,
            "active_workers": len(running), "maximum_workers": max_workers,
            "seconds_by_resource_group": timings,
            "eta_seconds_optimistic": eta,
            "estimated_remaining_compute_usd": min(eta, max(0, options.deadline - now)) * options.rate / 3600,
            "estimated_compute_usd_since_boot_request": max(0, now - options.started_at) * options.rate / 3600,
        })
        if status != "running":
            return 0 if status == "complete" else 1
        time.sleep(options.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--check-manifest", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--reserve-gib", type=int, default=6)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--started-at", type=int)
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--finalization-reserve", type=int, default=300)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--budget", type=float)
    options = parser.parse_args()
    if options.check_manifest:
        jobs = read_manifest(options.manifest)
        print(json.dumps(Counter(job["stream"] for job in jobs.values()), sort_keys=True))
        return 0
    for name in ("out", "artifact_root", "commit", "deadline", "rate", "budget", "started_at"):
        if getattr(options, name) is None:
            parser.error("--" + name.replace("_", "-") + " is required")
    if not 1 <= options.workers <= 12 or not 1 <= options.max_attempts <= 3 or options.rate <= 0 or options.budget <= 0 or options.finalization_reserve < 60:
        parser.error("Invalid worker, retry, finalization or authorized resource limits")
    options.deadline = min(options.deadline, options.started_at + int(3600 * options.budget / options.rate))
    import fcntl
    options.out.mkdir(parents=True, exist_ok=True)
    with (options.out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return schedule(options)


if __name__ == "__main__":
    raise SystemExit(main())