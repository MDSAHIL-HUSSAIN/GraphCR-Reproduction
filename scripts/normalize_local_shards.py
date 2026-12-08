from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
datasets = {item["experiment_id"]: item["dataset"] for item in manifest["experiments"]}
changed = 0
for path in (ROOT / "results" / "local" / "shards").glob("*.json"):
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = datasets.get(record.get("experiment_id"))
    if expected and record.get("dataset") != expected:
        record["implementation_dataset_label"] = record.get("dataset")
        record["dataset"] = expected
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
        changed += 1
print(json.dumps({"normalized": changed}))
