from __future__ import annotations

import json
from pathlib import Path

import yaml

from benchmark_local import OUTPUT, atomic_json, run_batch


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "configs/experiment_manifest_audited.yaml"
TARGETS = ["cfg-018b04878f1fc94c", "cfg-03d34ae1b1b8f885"]


manifest = yaml.safe_load((ROOT / MANIFEST).read_text(encoding="utf-8"))
by_id = {item["experiment_id"]: item for item in manifest["experiments"]}
report = json.loads(OUTPUT.read_text(encoding="utf-8"))
report.setdefault("supplemental_single_worker", [])
completed = {entry["experiments"][0]["experiment_id"] for entry in report["supplemental_single_worker"]
             if entry.get("experiments")}
for experiment_id in TARGETS:
    if experiment_id in completed:
        continue
    result = run_batch(1, [by_id[experiment_id]], MANIFEST)
    report["supplemental_single_worker"].append(result)
    atomic_json(OUTPUT, report)
    if result["experiments"][0]["exit_code"] != 0:
        raise SystemExit(f"Supplemental benchmark failed: {experiment_id}")
dataset_peaks: dict[str, list[float]] = {}
for batch in report.get("batches", []) + report.get("supplemental_single_worker", []):
    for experiment in batch.get("experiments", []):
        if experiment.get("peak_worker_gb") is not None:
            dataset_peaks.setdefault(experiment["dataset"], []).append(experiment["peak_worker_gb"])
report["per_dataset_peak_worker_gb"] = {name: max(values) for name, values in dataset_peaks.items()}
report["recommended_workers"] = 1
atomic_json(OUTPUT, report)
print(json.dumps(report["supplemental_single_worker"], indent=2))
