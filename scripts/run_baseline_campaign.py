from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-cloud" / "bin" / "python"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    output = ROOT / "results" / "cloud" / "shards"
    progress_path = ROOT / "results" / "cloud" / "baseline_progress.json"
    stop_path = ROOT / "results" / "cloud" / "STOP_AFTER_CURRENT_BASELINE"
    if stop_path.exists():
        stop_path.unlink()
    completed = {path.stem for path in output.glob("*.json")
                 if json.loads(path.read_text(encoding="utf-8")).get("execution_status") == "completed"}
    queue = [row for row in manifest["experiments"] if row.get("baseline_method") in {"err_louvain", "err_louvain_sim"}
             and row["status"] == "pending" and row["experiment_id"] not in completed]
    queue.sort(key=lambda row: (row["dataset"] != "dexter_c0", row["experiment_id"]))
    state = {"status": "running", "queued": len(queue), "running": {}, "completed": [], "failed": {},
             "attempts": {}, "workers_requested": args.workers, "updated_utc": time.time()}
    running: dict[str, tuple[subprocess.Popen, object, dict]] = {}
    logs = ROOT / "logs" / "cloud" / "baselines"
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "NUMEXPR_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    while queue or running:
        for experiment_id, (process, stream, experiment) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            running.pop(experiment_id)
            state["running"].pop(experiment_id, None)
            shard = output / f"{experiment_id}.json"
            successful = code == 0 and shard.exists() and json.loads(shard.read_text(encoding="utf-8")).get("execution_status") == "completed"
            if successful:
                state["completed"].append(experiment_id)
                state["failed"].pop(experiment_id, None)
            else:
                attempts = state["attempts"].get(experiment_id, 0) + 1
                state["attempts"][experiment_id] = attempts
                if attempts <= args.max_retries:
                    queue.append(experiment)
                else:
                    state["failed"][experiment_id] = {"attempts": attempts, "permanent": True}
        while not stop_path.exists() and queue and len(running) < args.workers:
            experiment = queue.pop(0)
            experiment_id = experiment["experiment_id"]
            stream = (logs / f"{experiment_id}.log").open("a", encoding="utf-8")
            process = subprocess.Popen([str(PYTHON), str(ROOT / "scripts" / "run_baseline_experiment.py"),
                                        "--experiment-id", experiment_id], cwd=ROOT, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            running[experiment_id] = (process, stream, experiment)
            state["running"][experiment_id] = {"pid": process.pid, "started_utc": time.time()}
        state.update({"queued": len(queue), "updated_utc": time.time()})
        atomic_json(progress_path, state)
        if stop_path.exists() and not running:
            state["status"] = "paused_deadline_resumable"
            atomic_json(progress_path, state)
            return
        if queue or running:
            time.sleep(1)
    state["status"] = "complete" if not state["failed"] else "complete_with_failures"
    state["updated_utc"] = time.time()
    atomic_json(progress_path, state)
    if state["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
