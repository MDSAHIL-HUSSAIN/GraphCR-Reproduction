"""Run outstanding independent graph jobs alongside the existing coordinator."""
from pathlib import Path
from subprocess import Popen
from time import sleep
import json
import os
import sys

import psutil

root = Path.cwd()
run = root / "research" / "refinement_runs"
stage = run / "parallel_stage"
sys.path.insert(0, str(root / "research"))
from run_partition_refinement import environment, plan

manifest = json.loads((run / "manifest.json").read_text())
if plan() != manifest:
    raise SystemExit("Current code or configuration differs from the running campaign")
jobs = [job["id"] for job in manifest]
primary = psutil.Process(int(sys.argv[1]))
primary_started = primary.create_time()
memory_mib = {"dexter_c50": 650, "dexter_c100": 600, "musicbrainz": 900, "wdc": 450}
priority = [
    "musicbrainz_0.35_31", "dexter_c100_0.3_31", "musicbrainz_0.4_31",
    "dexter_c100_0.5_31", "musicbrainz_0.45_31", "dexter_c100_0.7_31",
    "wdc_-1_31", "dexter_c50_0.7_31", "dexter_c50_0.5_31", "dexter_c50_0.3_31",
]
requirements = {job["id"]: memory_mib[job["dataset"]]
                for job in manifest if job["dataset"] in memory_mib}
by_id = {job["id"]: job for job in manifest}
mib = 1024 ** 2
headroom = 1400
limit = 3
active = {}
attempted = set()


def primary_active():
    return primary.is_running() and primary.create_time() == primary_started


def coordinator_index():
    started = [i for i, jid in enumerate(jobs) if (run / "logs" / f"{jid}.log").exists()]
    return max(started, default=-1)


def publish(jid):
    record = f"{jid}.json"
    artifact = f"{jid}.artifacts.json"
    result = json.loads((stage / "raw" / record).read_text())
    bundle = json.loads((stage / "raw" / artifact).read_text())
    if (result["status"] != "completed" or
            result["config_hash"] != bundle["config_hash"] or
            result["config_hash"] != by_id[jid]["config_hash"]):
        raise ValueError("Staged result failed campaign identity validation")
    if coordinator_index() >= jobs.index(jid) or (run / "raw" / record).exists():
        print("Primary coordinator has reached", jid, "staged copy kept separately", flush=True)
        return
    for name in (artifact, record):
        try:
            os.link(stage / "raw" / name, run / "raw" / name)
        except FileExistsError:
            print("Existing primary artifact preserved for", jid, flush=True)
            return
    f1 = {arm: row["f1"] for arm, row in result["arms"].items()}
    print("Completed", jid, json.dumps(f1), flush=True)


def unallocated_rss():
    pending = 0
    for jid, child in active.items():
        try:
            handle = psutil.Process(child.pid)
            used = sum(p.memory_info().rss for p in [handle, *handle.children(recursive=True)])
        except psutil.Error:
            used = 0
        pending += max(0, requirements[jid] - used // mib)
    return pending


(stage / "logs").mkdir(parents=True, exist_ok=True)
print("Parallel assistant active, up to", limit, "additional workers", flush=True)
while True:
    for jid, child in list(active.items()):
        status = child.poll()
        if status is None:
            continue
        del active[jid]
        if status:
            print("Auxiliary job failed", jid, status, "primary coordinator will handle it", flush=True)
            continue
        try:
            publish(jid)
        except (OSError, ValueError) as error:
            print("Could not publish", jid, str(error), "primary coordinator will handle it", flush=True)

    idx = coordinator_index()
    eligible = [jid for jid in priority if jid not in attempted and jobs.index(jid) > idx + 1
                and not (run / "raw" / f"{jid}.json").exists()]
    if not primary_active():
        eligible = []
    if not active and not eligible:
        break
    for jid in eligible:
        if len(active) >= limit:
            break
        available = psutil.virtual_memory().available // mib - unallocated_rss()
        if available < headroom + requirements[jid]:
            continue
        attempted.add(jid)
        with (stage / "logs" / f"{jid}.log").open("ab") as log:
            active[jid] = Popen([sys.executable, "-u", str(root / "research" / "run_partition_refinement.py"),
                                "--worker", jid, "--out", str(stage)], env=environment(), cwd=root,
                               stdout=log, stderr=log)
        print("Started", jid, "PID", active[jid].pid, "available MiB", available, flush=True)
    sleep(4)

