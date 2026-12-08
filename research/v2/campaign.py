"""Autonomous development, frozen repeated seeds and report orchestration."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time

import report
import repeated
import run
from inputs import file_hash, jobs, read_json
from recovery import ARMS

import psutil

GIB = 1024**3
RATE = 12*.03319155+64*.004446
STOP = False


def stop(*_):
    global STOP
    STOP = True


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def done(out, job):
    folder = out/job["id"]
    if not (folder/"cache.json").exists():
        return False
    meta = read_json(folder/"cache.json")
    return all(run.valid_arm(folder, a, meta["identity"], meta["evidence_sha256"]) for a in ARMS)


def progress(out, phase, requested, complete, active, queue, failed, expected, deadline, future=0):
    mem = psutil.virtual_memory()
    now = time.time()
    per_worker = {j: dict(pid=p.pid, elapsed_seconds=now-start, current_ram_bytes=rss, peak_ram_bytes=peak)
                  for j,(p, start, rss, peak) in active.items()}
    work = sum(expected[j] for j in queue)+sum(max(1,expected[j]-(now-v[1])) for j,v in active.items())+future
    slots = min(12, len(active)+len(queue)) or 12
    eta = max(work/slots, max((expected[j] for j in queue), default=0))
    counts = {}
    partial = {}
    for job in requested:
        name = job["id"]
        arms = {}
        for a in ARMS:
            path = out/name/f"{a}.json"
            if path.is_file():
                row = read_json(path)
                arms[a] = dict(f1=row["f1"], gain_pp=row["gain_pp"])
        partial[name] = arms
        seed = job["config"]["seed"]
        counts[seed] = counts.get(seed, 0) + len(arms)
    run.save(out/"progress.json", dict(phase=phase, planned_evaluations=208, completed_by_seed=counts,
             completed_jobs=sorted(complete), queued_jobs=queue, active_workers=len(active),
             running_jobs=per_worker, failed_jobs=failed, cpu_pct=psutil.cpu_percent(), max_workers=12,
             available_ram_bytes=mem.available, total_ram_bytes=mem.total, eta_seconds=eta,
             estimated_remaining_compute_usd=RATE*min(eta,max(0,deadline-now))/3600,
             deadline_utc=datetime.fromtimestamp(deadline, tz=datetime.now().astimezone().tzinfo).isoformat(),
             partial_f1=partial))


def schedule(out, phase, requested, measurements, deadline, prior=(), max_workers=12, future=0):
    pending = {}
    complete = {j["id"] for j in prior if done(out, j)}
    expected, peak_policy = {}, {}
    for job in requested:
        name = job["id"]
        pre = measurements[name.rsplit("_",1)[0]]
        expected[name] = max(10, pre["seconds"] * (1.4 if phase == "repeated" else .6))
        peak_policy[name] = max(512*1024**2, int(1.75*pre["peak_ram_bytes"]))
        if done(out, job):
            complete.add(name)
        else:
            pending[name] = 0
    failed, active = {}, {}
    reserve = 6*GIB
    while pending or active:
        for name,(process,start,rss,peak) in list(active.items()):
            code = process.poll()
            if code is None:
                try:
                    rss = psutil.Process(process.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    rss = 0
                peak_policy[name] = max(peak_policy[name], int(1.3*rss))
                active[name] = process,start,rss,max(peak,rss)
                continue
            del active[name]
            if code == 0 and done(out, next(j for j in requested if j["id"] == name)):
                complete.add(name)
                failed.pop(name,None)
            else:
                failed[name] = f"worker exit {code}"
                if attempts[name] < 2:
                    pending[name] = attempts[name]
        remaining = deadline-time.time()
        available = psutil.virtual_memory().available-reserve
        available -= sum(max(0, peak_policy[j]-v[2]) for j,v in active.items())
        queue = sorted(pending,key=lambda j:(-expected[j],j))
        for name in queue:
            if STOP or remaining <= expected[name]+120 or len(active) >= max_workers:
                continue
            if available < peak_policy[name]:
                continue
            attempts[name] = pending.pop(name)+1
            available -= peak_policy[name]
            folder = out/name
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/"worker.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-B", str(run.HERE/"campaign_worker.py"),
                                            name, str(out)], stdout=log, stderr=subprocess.STDOUT)
            active[name] = process,time.time(),0,0
        progress(out, phase, [*prior,*requested], complete, active, sorted(pending), failed,
                 expected, deadline, future)
        if STOP or time.time() >= deadline-60:
            for process,*_ in active.values():
                process.terminate()
            for process,*_ in active.values():
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            break
        if not active and pending and remaining <= min(expected[j]+120 for j in pending):
            break
        if pending or active:
            time.sleep(1)
    return all(j["id"] in complete for j in requested), failed


attempts = {}


def campaign(out, deadline, max_workers):
    development = jobs()
    remaining = repeated.manifest()
    preflight = report.feasibility(out)
    if not preflight["passed"]:
        run.save(out/"campaign_status.json", dict(status="feasibility_failed", repeated_started=False))
        return 0
    measurements = {r["id"].rsplit("_",1)[0]:r for r in preflight["rows"]}
    freeze = dict(configuration=run.CONFIG_DATA, source={p.name:file_hash(p) for p in run.HERE.glob("*.py")},
                  dev={j["id"]:run.identity(j) for j in development},
                  repeated={j["id"]:repeated.registered(j) for j in remaining})
    freeze_file = out/"campaign_manifest.json"
    if freeze_file.is_file() and read_json(freeze_file) != freeze:
        raise ValueError("Frozen V2 manifest changed")
    run.save(freeze_file,freeze)
    repeated_work = 3*sum(r["seconds"] for r in preflight["rows"])
    completed, failures = schedule(out,"development",development,measurements,deadline,
                                   max_workers=max_workers,future=repeated_work)
    dev = report.audit_jobs(out,development,partial=not completed)
    if not completed:
        report.write_results(out,dev,[],"development_incomplete")
        return 1
    gains = report.comparisons(dev)
    best_gain = max(gains[f"{a}_over_v1"]["mean_gain_pp"] for a in ARMS)
    serious = {a:sum(r["arm"]==a and (r["gain_pp"] < -5 or r["largest_pair_exposure"] >= 100000)
                     for r in dev) for a in ARMS}
    gate = any(gains[f"{a}_over_v1"]["mean_gain_pp"] >= run.CONFIG_DATA["min_feasible_mean_gain_pp"]
               and not serious[a] for a in ARMS)
    run.save(out/"development_gate.json",dict(passed=gate,best_gain_pp=best_gain,
                                              comparisons=gains,serious_failures=serious))
    if not gate:
        report.write_results(out,dev,[],"development_gate_failed")
        return 0
    run.save(out/"V2_FREEZE.json",freeze)
    finished, failures = schedule(out,"repeated",remaining,measurements,deadline,prior=development,
                                  max_workers=max_workers)
    confirm = report.audit_jobs(out,remaining,partial=not finished)
    results = report.write_results(out,dev,confirm,"complete" if finished else "repeated_incomplete")
    run.save(out/"campaign_status.json",dict(status=results["status"],repeated_started=True,
                                             failures=failures,completed=len(dev)+len(confirm)))
    return int(not finished)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=run.OUT)
    parser.add_argument("--deadline", type=float, required=True, help="Absolute authorized Unix deadline")
    parser.add_argument("--max-workers", type=int, choices=range(1,13),default=12)
    args = parser.parse_args()
    if args.deadline <= time.time()+120:
        parser.error("Authorized deadline has expired or is too close")
    signal.signal(signal.SIGTERM,stop)
    with lock(args.out/"campaign.lock"):
        return campaign(args.out,args.deadline,args.max_workers)


if __name__ == "__main__":
    raise SystemExit(main())

