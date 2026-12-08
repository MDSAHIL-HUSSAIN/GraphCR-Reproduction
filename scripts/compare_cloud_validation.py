from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "results" / "local" / "shards"
CLOUD = ROOT / "results" / "cloud" / "validation"
OUTPUT = ROOT / "results" / "benchmarks" / "cloud_numerical_validation.json"
IDS = [
    "cfg-018b04878f1fc94c",  # Dexter C0
    "cfg-01395eeebc3e7021",  # Dexter C50
    "cfg-01e2528d2a7a730d",  # Dexter C100
    "cfg-03d34ae1b1b8f885",  # MusicBrainz
    "cfg-0244687e70d6b626",  # WDC
]
METRICS = ("tp", "fp", "fn", "precision", "recall", "f1")


def main() -> None:
    comparisons = []
    valid = True
    for experiment_id in IDS:
        local = json.loads((LOCAL / f"{experiment_id}.json").read_text(encoding="utf-8"))
        cloud = json.loads((CLOUD / f"{experiment_id}.json").read_text(encoding="utf-8"))
        deltas = {key: cloud.get(key) - local.get(key) for key in METRICS}
        exact = all(delta == 0 for delta in deltas.values())
        completed = cloud.get("execution_status") == "completed"
        valid &= completed
        comparisons.append({
            "experiment_id": experiment_id,
            "dataset": local["dataset"],
            "configuration_hash_matches": cloud.get("canonical_hash") == local.get("canonical_hash"),
            "input_checksum_matches": cloud.get("input_graph_checksum") == local.get("input_graph_checksum"),
            "cloud_execution_status": cloud.get("execution_status"),
            "local_elapsed_seconds": local.get("elapsed_seconds"),
            "cloud_elapsed_seconds": cloud.get("elapsed_seconds"),
            "metric_deltas_cloud_minus_local": deltas,
            "metrics_exact": exact,
        })
    report = {
        "valid": valid and all(item["configuration_hash_matches"] and item["input_checksum_matches"] for item in comparisons),
        "interpretation": "Dependency-stack numerical differences are reported, never algorithmically forced.",
        "comparisons": comparisons,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(OUTPUT)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
