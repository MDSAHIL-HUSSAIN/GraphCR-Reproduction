from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import psutil
import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-cloud" / "bin" / "python"
OUTPUT = ROOT / "results" / "benchmarks" / "cloud_worker_benchmark.json"
SHARDS = ROOT / "results" / "cloud" / "shards"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def process_tree_rss(pid: int) -> int:
    try:
        process = psutil.Process(pid)
        return process.memory_info().rss + sum(child.memory_info().rss for child in process.children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def select_experiments(rows: list[dict], assignments: dict[str, str]) -> list[dict]:
    eligible = [row for row in rows if row["status"] == "pending"
                and row.get("baseline_method") == "graphcr"
                and assignments.get(row["experiment_id"]) == "cloud"
                and not (SHARDS / f"{row['experiment_id']}.json").exists()]

    def candidates(dataset: str) -> list[dict]:
        values = [row for row in eligible if row["dataset"] == dataset]
        values.sort(key=lambda row: (
            row.get("selection_strategy") not in {"bootstrap_comb", "bootstrap"},
            -int(row.get("labeling_budget", 0)),
            -int(row.get("bootstrap_classifier_count", 0)),
            row["experiment_id"],
        ))
        return values

    plan = []
    # WDC has no cloud-owned pending rows (its canonical rows are already complete locally),
    # so the WDC full-size validation is retained separately rather than duplicated here.
    requested = {"dexter_c0": 6, "dexter_c50": 2, "dexter_c100": 2, "musicbrainz": 2}
    for dataset, count in requested.items():
        chosen = candidates(dataset)[:count]
        if len(chosen) != count:
            raise RuntimeError(f"Insufficient {dataset} candidates for 12-worker benchmark")
        plan.extend(chosen)
    return plan


def main() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    assignments = json.loads((ROOT / "configs" / "execution_assignments.json").read_text(encoding="utf-8"))
    experiments = select_experiments(manifest["experiments"], assignments)
    environment = os.environ.copy()
    environment.update({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "GRAPHCR_INNER_JOBS": "1", "GRAPHCR_COSINE_BLOCK_ROWS": "4096",
        "PYTHONHASHSEED": "0",
    })
    SHARDS.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "logs" / "cloud" / "benchmark_12_workers"
    logs.mkdir(parents=True, exist_ok=True)
    running = []
    for experiment in experiments:
        stream = (logs / f"{experiment['experiment_id']}.log").open("w", encoding="utf-8")
        command = [str(PYTHON), str(ROOT / "scripts" / "run_local_experiment.py"),
                   "--experiment-id", experiment["experiment_id"],
                   "--output-dir", "results/cloud/shards", "--artifact-dir", "results/cloud/legacy"]
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        running.append((process, stream, experiment))

    started = time.time()
    disk_before = psutil.disk_io_counters()
    cpu_samples, used_samples, available_samples = [], [], []
    peaks = {experiment["experiment_id"]: 0 for _, _, experiment in running}
    while any(process.poll() is None for process, _, _ in running):
        cpu_samples.append(psutil.cpu_percent(interval=1))
        memory = psutil.virtual_memory()
        used_samples.append(memory.used)
        available_samples.append(memory.available)
        for process, _, experiment in running:
            peaks[experiment["experiment_id"]] = max(peaks[experiment["experiment_id"]], process_tree_rss(process.pid))
    elapsed = time.time() - started
    disk_after = psutil.disk_io_counters()
    results = []
    for process, stream, experiment in running:
        stream.close()
        shard_path = SHARDS / f"{experiment['experiment_id']}.json"
        shard = json.loads(shard_path.read_text(encoding="utf-8")) if shard_path.exists() else {}
        results.append({
            "experiment_id": experiment["experiment_id"], "dataset": experiment["dataset"],
            "budget": experiment.get("labeling_budget"), "selection_strategy": experiment.get("selection_strategy"),
            "exit_code": process.returncode, "execution_status": shard.get("execution_status"),
            "elapsed_seconds": shard.get("elapsed_seconds"), "f1": shard.get("f1"),
            "peak_worker_gb": peaks[experiment["experiment_id"]] / 1024**3,
        })
    successful = sum(item["exit_code"] == 0 and item["execution_status"] == "completed" for item in results)
    by_dataset: dict[str, list[float]] = {}
    for item in results:
        by_dataset.setdefault(item["dataset"], []).append(item["peak_worker_gb"])
    report = {
        "valid": successful == 12,
        "workers_requested": 12, "workers_started": 12, "threads_per_worker": 1,
        "c0_workers_started": 6, "physical_memory_reserve_gb": 6,
        "started_utc": started, "finished_utc": time.time(), "elapsed_seconds": elapsed,
        "successful_experiments": successful, "experiments_per_hour": successful * 3600 / elapsed,
        "mean_cpu_percent": statistics.fmean(cpu_samples), "max_cpu_percent": max(cpu_samples),
        "peak_system_used_ram_gb": max(used_samples) / 1024**3,
        "minimum_available_ram_gb": min(available_samples) / 1024**3,
        "per_dataset_peak_worker_gb": {key: max(values) for key, values in by_dataset.items()},
        "disk_read_gb": (disk_after.read_bytes - disk_before.read_bytes) / 1024**3,
        "disk_write_gb": (disk_after.write_bytes - disk_before.write_bytes) / 1024**3,
        "thermal_monitoring": "CPU temperature and throttling sensors are not exposed by this GCE guest.",
        "canonical_reuse": "All successful shards are retained in results/cloud/shards and excluded by the campaign scheduler.",
        "experiments": results,
    }
    atomic_json(OUTPUT, report)
    print(json.dumps(report, indent=2))
    if not report["valid"] or report["minimum_available_ram_gb"] < 6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
