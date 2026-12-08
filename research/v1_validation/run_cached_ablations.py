"""Run all exact cached V1 ablations using modest local resources."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from research.v1_validation.ablation_inputs import jobs
from research.v1_validation.schedule import save, THREAD_VARIABLES


def run(out, slots):
    pending = sorted((name for name, job in jobs().items() if job["config"]["seed"] != 31),
                     key=lambda name: (not name.startswith("dexter_c0"), name))
    active, failed, complete = {}, {}, set()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0")
    env.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    ready_at = None
    while pending or active:
        for name, process in list(active.items()):
            status = process.poll()
            if status == 0 and (out / name / "result.json").exists():
                complete.add(name)
                del active[name]
            elif status is not None:
                failed[name] = status
                del active[name]
        available = psutil.virtual_memory().available
        for _ in range(min(len(pending), slots - len(active))):
            if available < (1.5 + 0.45) * 2 ** 30:
                break
            name = pending.pop(0)
            with (out / f"{name}.log").open("a", encoding="utf-8") as log:
                active[name] = subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).with_name("ablation.py")),
                     "run", name, "--out", str(out)],
                    stdout=log, stderr=subprocess.STDOUT, env=env,
                )
            available -= int(0.45 * 2**30)
        ready_at = None if active or not pending else ready_at or time.monotonic()
        save(out / "progress.json", {
            "planned_jobs": 39, "complete": len(complete), "running": sorted(active),
            "pending": pending, "failed": failed,
        })
        if ready_at is not None and time.monotonic() - ready_at > 30:
            raise RuntimeError("Local memory reserve prevents admitting a worker.")
        if pending or active:
            time.sleep(0.3)
    print(json.dumps({"complete": len(complete), "failed": failed}))
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    raise SystemExit(run(args.out.resolve(), args.slots))
