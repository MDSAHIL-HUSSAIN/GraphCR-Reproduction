from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import yaml


ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    DEFAULT_PYTHON = ROOT / ".venv-local" / "Scripts" / "python.exe"
else:
    DEFAULT_PYTHON = ROOT / ".venv-cloud" / "bin" / "python"
PYTHON = Path(os.environ.get("GRAPHCR_PYTHON", str(DEFAULT_PYTHON)))
DEFAULT_PROGRESS = ROOT / "results" / "local" / "progress.json"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def memory_gb(experiment: dict) -> float:
    defaults = {"dexter_c0": 4.5, "musicbrainz": 1.5, "dexter_c100": 1.2, "dexter_c50": 1.0, "wdc": 0.8}
    estimate_paths = [
        ROOT / "results" / "benchmarks" / "cloud_worker_benchmark.json",
        ROOT / "results" / "benchmarks" / "local_worker_benchmark.json",
    ]
    for estimates_path in estimate_paths:
        if estimates_path.exists():
            estimates = json.loads(estimates_path.read_text(encoding="utf-8")).get("per_dataset_peak_worker_gb", {})
            if experiment["dataset"] in estimates:
                return max(0.5, float(estimates[experiment["dataset"]]) * 1.25)
    return defaults.get(experiment["dataset"], 1.5)


def pid_exists(pid: int) -> bool:
    return psutil.pid_exists(pid)


def active_experiment_processes() -> dict[str, int]:
    """Return experiment IDs for workers not owned by this scheduler.

    This lets a newly launched scheduler fill unused capacity while an earlier
    benchmark drains, without ever duplicating those in-flight canonical IDs.
    """
    active: dict[str, int] = {}
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = process.info.get("cmdline") or []
            if not any(str(part).endswith("run_local_experiment.py") for part in command):
                continue
            if "--experiment-id" not in command:
                continue
            index = command.index("--experiment-id")
            active[str(command[index + 1])] = int(process.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied, IndexError, ValueError):
            continue
    return active


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-aware GraphCR local campaign scheduler")
    parser.add_argument("--manifest", default="configs/experiment_manifest_audited.yaml")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--reserve-gb", type=float, default=3.0)
    parser.add_argument("--max-c0-workers", type=int, default=1)
    parser.add_argument("--prioritize-c0", action="store_true")
    parser.add_argument("--assignment", default="local")
    parser.add_argument("--assignments", default="configs/execution_assignments.json")
    parser.add_argument("--progress-path", default=str(DEFAULT_PROGRESS.relative_to(ROOT)))
    parser.add_argument("--output-dir", default="results/local/shards")
    parser.add_argument("--artifact-dir", default="results/local/legacy")
    parser.add_argument("--log-dir", default="logs/local")
    parser.add_argument("--deadline-hours", type=float, default=0.0)
    parser.add_argument("--drain-before-deadline-minutes", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    progress_path = ROOT / args.progress_path
    stop_request = progress_path.parent / "STOP_AFTER_CURRENT"
    if args.resume and stop_request.exists():
        stop_request.unlink()

    os.environ.update({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "GRAPHCR_INNER_JOBS": "1", "GRAPHCR_COSINE_BLOCK_ROWS": "4096",
        "PYTHONHASHSEED": "0",
    })
    manifest = yaml.safe_load((ROOT / args.manifest).read_text(encoding="utf-8"))
    rows_by_id = {item["experiment_id"]: item for item in manifest["experiments"]}
    assignment_path = ROOT / args.assignments
    assignments = json.loads(assignment_path.read_text(encoding="utf-8")) if assignment_path.exists() else {}
    shard_roots = [ROOT / "results" / "local" / "shards", ROOT / args.output_dir]
    finished_shards = set()
    for shard_root in shard_roots:
        finished_shards.update(
            path.stem for path in shard_root.glob("*.json")
            if json.loads(path.read_text(encoding="utf-8")).get("execution_status") == "completed"
        )
    prior = {}
    if args.resume and progress_path.exists():
        prior = json.loads(progress_path.read_text(encoding="utf-8"))
    attempts = {key: int(value) for key, value in prior.get("attempts", {}).items()}
    external_watch = active_experiment_processes()
    queue = [item for item in manifest["experiments"]
             if item["status"] == "pending" and item.get("baseline_method") == "graphcr"
             and assignments.get(item["experiment_id"], "local") == args.assignment
             and item["experiment_id"] not in finished_shards
             and item["experiment_id"] not in external_watch
             and attempts.get(item["experiment_id"], 0) <= args.max_retries]
    queue.sort(key=lambda item: (
        item["dataset"] != "dexter_c0" if args.prioritize_c0 else item["dataset"] == "dexter_c0",
        memory_gb(item), item["experiment_id"],
    ))

    started_utc = time.time()
    deadline_utc = started_utc + args.deadline_hours * 3600 if args.deadline_hours > 0 else None
    stop_admitting_utc = (deadline_utc - args.drain_before_deadline_minutes * 60) if deadline_utc else None
    state = {"status": "running", "scheduler_pid": os.getpid(), "workers_requested": args.workers,
             "max_c0_workers": args.max_c0_workers,
             "prioritize_c0": args.prioritize_c0,
             "reserve_gb": args.reserve_gb, "queued": len(queue), "running": {},
             "completed": sorted(finished_shards), "failed": prior.get("failed", {}),
             "attempts": attempts, "updated_utc": time.time(),
             "external_running": {key: {"pid": pid, "source": "preexisting_worker"}
                                  for key, pid in external_watch.items()},
             "started_utc": started_utc, "authorized_deadline_utc": deadline_utc,
             "stop_admitting_utc": stop_admitting_utc,
             "checkpoint_policy": "atomic result per canonical experiment; graceful stop finishes active experiments"}
    atomic_json(progress_path, state)
    running: dict[str, tuple[subprocess.Popen, object, dict]] = {}
    logs = ROOT / args.log_dir
    logs.mkdir(parents=True, exist_ok=True)

    while queue or running or external_watch:
        current_external = active_experiment_processes()
        for experiment_id in list(external_watch):
            if experiment_id in current_external:
                external_watch[experiment_id] = current_external[experiment_id]
                continue
            external_watch.pop(experiment_id, None)
            shard = ROOT / args.output_dir / f"{experiment_id}.json"
            if shard.exists() and json.loads(shard.read_text(encoding="utf-8")).get("execution_status") == "completed":
                if experiment_id not in state["completed"]:
                    state["completed"].append(experiment_id)
                state["failed"].pop(experiment_id, None)
            elif experiment_id in rows_by_id:
                attempts[experiment_id] = attempts.get(experiment_id, 0) + 1
                state["attempts"] = attempts
                if attempts[experiment_id] <= args.max_retries:
                    queue.append(rows_by_id[experiment_id])
                else:
                    state["failed"][experiment_id] = {
                        "exit_code": None, "attempts": attempts[experiment_id], "permanent": True,
                        "reason": "Preexisting worker exited without a valid completed shard",
                    }
        state["external_running"] = {key: {"pid": pid, "source": "preexisting_worker"}
                                     for key, pid in external_watch.items()}
        for experiment_id, (process, stream, experiment) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            running.pop(experiment_id)
            state["running"].pop(experiment_id, None)
            shard = ROOT / args.output_dir / f"{experiment_id}.json"
            if code == 0 and shard.exists() and json.loads(shard.read_text(encoding="utf-8")).get("execution_status") == "completed":
                state["completed"].append(experiment_id)
                state["failed"].pop(experiment_id, None)
            else:
                attempts[experiment_id] = attempts.get(experiment_id, 0) + 1
                state["attempts"] = attempts
                failure = {"exit_code": code, "log": str(logs / f"{experiment_id}.log"),
                           "attempts": attempts[experiment_id]}
                state["failed"][experiment_id] = failure
                if attempts[experiment_id] <= args.max_retries:
                    queue.append(experiment)
                else:
                    failure["permanent"] = True

        draining = stop_request.exists() or (stop_admitting_utc is not None and time.time() >= stop_admitting_utc)
        if draining:
            state["status"] = "draining_to_resumable_stop" if stop_request.exists() else "draining_for_deadline"
        c0_running = sum(item[2]["dataset"] == "dexter_c0" for item in running.values())
        c0_running += sum(rows_by_id.get(key, {}).get("dataset") == "dexter_c0" for key in external_watch)
        admission_budget_gb = max(0.0, psutil.virtual_memory().available / (1024 ** 3) - args.reserve_gb)
        admitted = True
        while not draining and queue and len(running) + len(external_watch) < args.workers and admitted:
            admitted = False
            for index, experiment in enumerate(queue):
                if experiment["dataset"] == "dexter_c0" and c0_running >= args.max_c0_workers:
                    continue
                required_gb = memory_gb(experiment)
                if admission_budget_gb < required_gb:
                    continue
                queue.pop(index)
                experiment_id = experiment["experiment_id"]
                log_stream = (logs / f"{experiment_id}.log").open("a", encoding="utf-8")
                command = [str(PYTHON), str(ROOT / "scripts" / "run_local_experiment.py"),
                           "--manifest", args.manifest, "--experiment-id", experiment_id,
                           "--output-dir", args.output_dir, "--artifact-dir", args.artifact_dir]
                process = subprocess.Popen(
                    command, cwd=ROOT, env=os.environ.copy(), stdout=log_stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                running[experiment_id] = (process, log_stream, experiment)
                state["running"][experiment_id] = {"pid": process.pid, "started_utc": time.time(),
                                                     "estimated_memory_gb": memory_gb(experiment)}
                if experiment["dataset"] == "dexter_c0":
                    c0_running += 1
                admission_budget_gb -= required_gb
                admitted = True
                break
        state.update({"queued": len(queue), "updated_utc": time.time(),
                      "available_memory_gb": psutil.virtual_memory().available / (1024 ** 3)})
        atomic_json(progress_path, state)
        if draining and not running and not external_watch:
            state["status"] = "paused_deadline_resumable" if not stop_request.exists() else "paused_resumable"
            state["updated_utc"] = time.time()
            atomic_json(progress_path, state)
            return
        if queue and not running and not external_watch:
            state["status"] = "blocked_insufficient_physical_memory"
            atomic_json(progress_path, state)
            raise SystemExit("No task fits in currently available physical memory")
        if queue or running:
            time.sleep(2)

    state["status"] = "complete" if not state["failed"] else "complete_with_failures"
    state["updated_utc"] = time.time()
    atomic_json(progress_path, state)


if __name__ == "__main__":
    main()
