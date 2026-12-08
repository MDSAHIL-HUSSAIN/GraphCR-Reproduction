from __future__ import annotations

import json
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "results" / "tables" / "initial_graph_metrics.json").read_text(encoding="utf-8"))
    by_key = {(row["dataset"], float(row["threshold"])): row for row in metrics if row.get("status") == "verified"}
    output = ROOT / "results" / "cloud" / "shards"
    completed = []
    for row in manifest["experiments"]:
        if row.get("baseline_method") != "input_graph":
            continue
        evidence = by_key.get((row["dataset"], float(row["threshold"])))
        if evidence is None:
            raise RuntimeError(f"Missing verified E01 evidence for {row['dataset']} {row['threshold']}")
        record = {
            **row, **evidence,
            "experiment_id": row["experiment_id"], "canonical_hash": row["canonical_hash"],
            "execution_status": "completed", "execution_kind": "dataset_integrity_validation",
            "execution_finished_utc": time.time(),
        }
        atomic_json(output / f"{row['experiment_id']}.json", record)
        completed.append(row["experiment_id"])
    print(json.dumps({"materialized_e01_validations": len(completed), "experiment_ids": completed}, indent=2))


if __name__ == "__main__":
    main()
