from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import psutil
import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-local" / "Scripts" / "python.exe"
OUTPUT = ROOT / "results" / "benchmarks" / "local_worker_benchmark.json"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def choose(rows: list[dict], dataset: str, used: set[str]) -> dict:
    choices = [row for row in rows if row["dataset"] == dataset and row["experiment_id"] not in used
               and row["status"] == "pending" and row.get("baseline_method") == "graphcr"]
    choices.sort(key=lambda row: (row["labeling_budget"], row["selection_strategy"] != "bootstrap", row["experiment_id"]))
    if not choices:
        raise RuntimeError(f"No pending benchmark candidate for {dataset}")
    used.add(choices[0]["experiment_id"])
    return choices[0]


def gpu_temperature() -> float | None:
    try:
        value = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                        text=True, timeout=10).strip().splitlines()[0]
        return float(value)
    except Exception:
        return None


def process_tree_rss(process: subprocess.Popen) -> int:
    try:
        parent = psutil.Process(process.pid)
        return parent.memory_info().rss + sum(child.memory_info().rss for child in parent.children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def run_batch(worker_count: int, experiments: list[dict], manifest: str) -> dict:
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "NUMEXPR_NUM_THREADS": "1", "GRAPHCR_INNER_JOBS": "1", "GRAPHCR_COSINE_BLOCK_ROWS": "4096"})
    log_dir = ROOT / "logs" / "benchmarks" / f"workers_{worker_count}"
    log_dir.mkdir(parents=True, exist_ok=True)
    running = []
    for experiment in experiments:
        stream = (log_dir / f"{experiment['experiment_id']}.log").open("w", encoding="utf-8")
        command = [str(PYTHON), str(ROOT / "scripts" / "run_local_experiment.py"), "--manifest", manifest,
                   "--experiment-id", experiment["experiment_id"]]
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        running.append((process, stream, experiment))
    started = time.time()
    disk_before = psutil.disk_io_counters()
    cpu_samples, memory_samples, gpu_temps = [], [], []
    per_worker_peak = {item[2]["experiment_id"]: 0 for item in running}
    while any(process.poll() is None for process, _, _ in running):
        cpu_samples.append(psutil.cpu_percent(interval=1))
        memory_samples.append(psutil.virtual_memory().used)
        temperature = gpu_temperature()
        if temperature is not None:
            gpu_temps.append(temperature)
        for process, _, experiment in running:
            per_worker_peak[experiment["experiment_id"]] = max(
                per_worker_peak[experiment["experiment_id"]], process_tree_rss(process))
    elapsed = time.time() - started
    disk_after = psutil.disk_io_counters()
    results = []
    for process, stream, experiment in running:
        stream.close()
        shard = ROOT / "results" / "local" / "shards" / f"{experiment['experiment_id']}.json"
        record = json.loads(shard.read_text(encoding="utf-8")) if shard.exists() else {}
        results.append({"experiment_id": experiment["experiment_id"], "dataset": experiment["dataset"],
                        "exit_code": process.returncode, "elapsed_seconds": record.get("elapsed_seconds"),
                        "f1": record.get("f1"), "peak_worker_gb": per_worker_peak[experiment["experiment_id"]] / 1024**3})
    return {"workers_requested": worker_count, "workers_started": len(experiments), "elapsed_seconds": elapsed,
            "experiments_per_hour": len(experiments) * 3600 / elapsed, "mean_cpu_percent": statistics.fmean(cpu_samples),
            "peak_system_ram_gb": max(memory_samples) / 1024**3, "gpu_temperature_c_max": max(gpu_temps) if gpu_temps else None,
            "cpu_temperature": "unavailable via Windows ACPI/WMI", "thermal_throttling": "not exposed by available sensors",
            "disk_read_gb": (disk_after.read_bytes - disk_before.read_bytes) / 1024**3,
            "disk_write_gb": (disk_after.write_bytes - disk_before.write_bytes) / 1024**3, "experiments": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs/experiment_manifest_audited.yaml")
    args = parser.parse_args()
    manifest = yaml.safe_load((ROOT / args.manifest).read_text(encoding="utf-8"))
    rows = manifest["experiments"]
    used: set[str] = set()
    plans = [
        (1, [choose(rows, "wdc", used)]),
        (2, [choose(rows, "dexter_c50", used), choose(rows, "dexter_c100", used)]),
        (4, [choose(rows, name, used) for name in ["dexter_c0", "musicbrainz", "wdc", "dexter_c100"]]),
        (12, [choose(rows, ["wdc", "dexter_c50", "dexter_c100", "musicbrainz"][i % 4], used) for i in range(12)]),
    ]
    if OUTPUT.exists():
        report = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        report = {"started_utc": time.time(), "manifest": args.manifest, "batches": []}
    atomic_json(OUTPUT, report)
    completed_worker_counts = {batch["workers_requested"] for batch in report["batches"]}
    for workers, experiments in plans:
        if workers in completed_worker_counts:
            continue
        total_gb = psutil.virtual_memory().total / 1024**3
        prior_peak = max((batch.get("peak_system_ram_gb", 0) for batch in report["batches"]), default=0)
        if workers >= 4 and prior_peak > total_gb - 2.5:
            report["batches"].append({
                "workers_requested": workers, "workers_started": 0, "admission_status": "rejected",
                "reason": "Measured lower-worker peak leaves less than the required 2.5 GiB physical-RAM reserve",
                "measured_prior_peak_system_ram_gb": prior_peak, "physical_ram_gb": total_gb,
                "experiments": [],
            })
            atomic_json(OUTPUT, report)
            continue
        batch = run_batch(workers, experiments, args.manifest)
        report["batches"].append(batch)
        atomic_json(OUTPUT, report)
        if any(item["exit_code"] != 0 for item in batch["experiments"]):
            raise SystemExit(f"Benchmark batch with {workers} workers failed")
    dataset_peaks: dict[str, list[float]] = {}
    for batch in report["batches"]:
        for experiment in batch["experiments"]:
            dataset_peaks.setdefault(experiment["dataset"], []).append(experiment["peak_worker_gb"])
    report["per_dataset_peak_worker_gb"] = {name: max(values) for name, values in dataset_peaks.items()}
    safe = [batch for batch in report["batches"] if batch.get("peak_system_ram_gb", float("inf")) < psutil.virtual_memory().total / 1024**3 - 2.5]
    report["recommended_workers"] = max(safe, key=lambda batch: batch["experiments_per_hour"])["workers_requested"] if safe else 1
    report["finished_utc"] = time.time()
    atomic_json(OUTPUT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
