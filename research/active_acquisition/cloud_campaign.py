"""Run the 52 CPAL jobs with a seed-31 phase and host memory admission."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time

from experiment import HERE, environment, load, output_lock, save
from run_confirmation import digest
import psutil

GIB = 1024**3
SEEDS = (31, 41, 59, 71)


def summarize(rows):
    def group(records):
        gains = [100*(r["metrics"]["graphcr_cpal_v1"]["f1"]-r["original"]["robust"]["f1"]) for r in records]
        return dict(jobs=len(gains), mean_gain_pp=mean(gains), sd_gain_pp=stdev(gains) if len(gains)>1 else 0.,
                    wins=sum(g>0 for g in gains), ties=sum(g==0 for g in gains), losses=sum(g<0 for g in gains),
                    original_v1_mean_f1=mean(r["original"]["robust"]["f1"] for r in records),
                    cpal_v1_mean_f1=mean(r["metrics"]["graphcr_cpal_v1"]["f1"] for r in records))
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"seed_{r['seed']}"].append(r)
        groups[r["dataset"]].append(r)
        groups[r["id"].rsplit("_",1)[0]].append(r)
        if r["seed"] != 31:
            groups["repeated_seeds"].append(r)
    for r in rows:
        after = r["metrics"]["graphcr_cpal_v1"]
        r["gains"] = {name:{m:after[m]-before[m] for m in ("f1","precision","recall","tp","fp","fn")}
                      for name, before in r["original"].items()}
    return dict(groups={name:group(members) for name,members in groups.items()},
                results=rows, all_oracle_budgets_verified=all(r["oracle_labels"] == 2000
                and r["refinement_oracle_queries"] == 0 and r["warm_start_verified"] for r in rows),
                methodology="Repeated seeds on the known benchmarks. WDC uses the reconstructed graph with "
                            "1,000 upstream supervised pairs and gold-conditioned eligibility.")


def launch(projected, refs, out, deadline, rate, cap, benchmark):
    cloud_env = environment()
    cloud_env["LOKY_MAX_CPU_COUNT"] = "1"
    by_id = {job["id"]:job for job in projected}
    if len(by_id) != 52 or any(sum(r["seed"] == seed for r in projected) != 13 for seed in SEEDS):
        raise ValueError("Expected 13 graphs across all four seeds")
    for task in projected:
        check = refs/task["id"]/"baseline.json"
        if digest(check) != task["baseline_sha256"]:
            raise ValueError(f"Reference receipt differs: {task['id']}")
    ready = {name for name in by_id if not (out/name/"final/result.json").is_file()}
    done = set(by_id)-ready
    for name in done:
        from cloud_worker import baseline, result
        manifest = {"jobs":projected}
        result(out, baseline(refs, manifest, name))
    attempts_path = out/"attempts.json"
    attempts = load(attempts_path) if attempts_path.exists() else {}
    failures = {}
    active = {}
    estimates = {}
    measured_ram = {}
    rows = {name:load(out/name/"final/result.json") for name in done}
    for name, info in by_id.items():
        baseline = load(refs/name/"baseline.json")
        seconds = baseline["historical_seconds"]
        graph = name.rsplit("_",1)[0]
        full = seconds.get("full", sum(seconds.values()))
        estimates[name] = max(60, full+benchmark[graph]["sample_seconds_per_counterfactual"]*4000)
        measured_ram[info["dataset"]] = 5*GIB
    for completed in rows.values():
        measured = completed["learning"]["wall_seconds"]+completed["refinement_seconds"]
        graph = completed["id"].rsplit("_",1)[0]
        for task in ready:
            if task.rsplit("_",1)[0] == graph:
                estimates[task] = max(60, measured)
        dataset = completed["dataset"]
        measured_ram[dataset] = max(2*GIB, int(1.35*max(r["peak_memory_bytes"] for r in rows.values()
                                                        if r["dataset"] == dataset)))
    usable_cpus = len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(), "cpu_affinity") else 12
    worker_cap = min(12, usable_cpus)
    status = "running"
    last_write = 0.
    while ready or active:
        now = time.time()
        for name, (process, start, rss, peak) in list(active.items()):
            code = process.poll()
            if code is None:
                try:
                    rss = psutil.Process(process.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    rss = 0
                active[name] = process,start,rss,max(rss,peak)
                dataset = by_id[name]["dataset"]
                measured_ram[dataset] = max(measured_ram[dataset], int(1.3*rss))
                continue
            del active[name]
            path = out/name/"final/result.json"
            if code == 0 and path.exists():
                rows[name] = load(path)
                done.add(name)
                failures.pop(name, None)
                measured_ram[by_id[name]["dataset"]] = max(2*GIB, int(1.35*max(
                    rows[j]["peak_memory_bytes"] for j in done if by_id[j]["dataset"] == by_id[name]["dataset"])))
                for task in ready:
                    if task.rsplit("_",1)[0] == name.rsplit("_",1)[0]:
                        estimates[task] = max(60, now-start)
            elif code in (-9, -15, 75) and attempts[name] < 3:
                failures[name] = f"recoverable worker exit {code}"
                measured_ram[by_id[name]["dataset"]] = max(measured_ram[by_id[name]["dataset"]]+GIB, int(1.5*peak))
                ready.add(name)
            else:
                failures[name] = f"worker exit {code}, inspect {name}/worker.log"
                status = "scientific_or_worker_failure"
        if now >= deadline-60:
            status = "deadline"
        phase = "seed_31" if any(by_id[n]["seed"] == 31 for n in ready|active.keys()) else "repeated_seeds"
        ram = psutil.virtual_memory()
        reserve = 5*GIB
        free = ram.available-reserve-sum(max(0, measured_ram[by_id[n]["dataset"]]-a[2])
                                         for n,a in active.items())
        if shutil.disk_usage(out).free < 2*GIB:
            status = "disk_limit"
        for name in sorted(ready, key=lambda n:(-estimates[n], n)):
            if status != "running" or len(active) >= worker_cap:
                break
            if phase == "seed_31" and by_id[name]["seed"] != 31:
                continue
            need = measured_ram[by_id[name]["dataset"]]
            if free < need or deadline-now <= estimates[name]+180:
                continue
            free -= need
            folder = out/name
            folder.mkdir(parents=True, exist_ok=True)
            attempts[name] = attempts.get(name, 0)+1
            save(attempts_path, attempts)
            with (folder/"worker.log").open("ab") as stream:
                stream.write(f"\n=== attempt {attempts[name]} {datetime.now(timezone.utc).isoformat()} ===\n".encode())
                stream.flush()
                p = subprocess.Popen([sys.executable, "-B", "-u", str(HERE/"cloud_worker.py"),
                                      "--references", str(refs), "--out", str(out), name],
                                     stdout=stream, stderr=subprocess.STDOUT, env=cloud_env)
            active[name] = p,now,0,0
            ready.remove(name)
        if not active and ready and status == "running":
            eligible = [n for n in ready if phase != "seed_31" or by_id[n]["seed"] == 31]
            if all(deadline-now <= estimates[n]+180 for n in eligible):
                status = "deadline_admission_limit"
            elif max(0, free) < min(measured_ram[by_id[n]["dataset"]] for n in eligible):
                status = "memory_admission_limit"
        def phase_eta(names):
            slots = sorted(max(0, estimates[n]-(now-active[n][1])) for n in names if n in active)
            slots += [0.] * (worker_cap-len(slots))
            for seconds in sorted((estimates[n] for n in names if n in ready), reverse=True):
                smallest = min(range(len(slots)), key=slots.__getitem__)
                slots[smallest] += seconds
            return max(slots, default=0.)
        remaining = ready | active.keys()
        eta = sum(phase_eta({n for n in remaining if (by_id[n]["seed"] == 31) == first})
                  for first in (True, False))
        if now-last_write >= 3 or not active:
            save(out/"progress.json", dict(phase=phase, status=status, planned=52,
                 completed=len(done), completed_by_seed={seed:sum(by_id[n]["seed"] == seed for n in done) for seed in SEEDS},
                 queued=sorted(ready), workers={n:dict(pid=a[0].pid, elapsed_seconds=now-a[1],
                      rss_bytes=a[2], peak_bytes=a[3]) for n,a in active.items()}, failed=failures,
                 active_workers=len(active), max_workers=worker_cap, cpu_pct=psutil.cpu_percent(),
                 available_ram_bytes=ram.available, eta_seconds=eta, benchmarked=bool(benchmark),
                 estimated_remaining_compute_usd=rate*min(eta,max(0.,deadline-now))/3600,
                 authorized_compute_usd=cap, deadline_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                 partial_f1={n:r["metrics"]["graphcr_cpal_v1"]["f1"] for n,r in sorted(rows.items())}))
            last_write = now
        if not active and status != "running":
            break
        if ready or active:
            time.sleep(1)
    finished = len(done) == 52
    save(out/"summary.json", dict(status="complete" if finished else status, failed=failures,
                                  completed=len(done), **summarize(list(rows.values()))))
    return 0 if finished else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--budget", type=float, required=True)
    args = parser.parse_args()
    manifest = load(args.references/"manifest.json")
    for name, expected in manifest["sources"].items():
        if digest(HERE/name) != expected:
            raise SystemExit(f"Campaign source mismatch at {name}")
    if args.deadline <= time.time() or (args.deadline-time.time())*args.rate/3600 > args.budget:
        raise SystemExit("Deadline exceeds the authorized compute cap or has expired")
    with output_lock(args.out/"campaign.lock"):
        return launch(manifest["jobs"], args.references, args.out, args.deadline, args.rate, args.budget,
                      load(args.references/"benchmark.json"))


if __name__ == "__main__":
    raise SystemExit(main())

