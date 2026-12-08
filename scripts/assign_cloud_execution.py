from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
completed = {path.stem for path in (ROOT / "results" / "local" / "shards").glob("*.json")
             if json.loads(path.read_text(encoding="utf-8")).get("execution_status") == "completed"}
assignments = {}
for row in manifest["experiments"]:
    if row["status"] == "pending" and row.get("baseline_method") == "graphcr":
        assignments[row["experiment_id"]] = "completed_local" if row["experiment_id"] in completed else "cloud"
destination = ROOT / "configs" / "execution_assignments.json"
temporary = destination.with_suffix(".json.tmp")
temporary.write_text(json.dumps(assignments, indent=2, sort_keys=True), encoding="utf-8")
temporary.replace(destination)
print(json.dumps({"cloud": sum(value == "cloud" for value in assignments.values()),
                  "completed_local": sum(value == "completed_local" for value in assignments.values()),
                  "output": str(destination)}, indent=2))
