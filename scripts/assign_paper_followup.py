from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / "configs" / "execution_assignments.json"
    assignments = json.loads(path.read_text(encoding="utf-8"))
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    added = {"cloud_followup_baseline": 0, "cloud_followup_validation": 0, "cloud_postprocess": 0}
    for row in manifest["experiments"]:
        method = row.get("baseline_method")
        if row["status"] != "pending":
            continue
        if method in {"err_louvain", "err_louvain_sim"}:
            assignments[row["experiment_id"]] = "cloud_followup_baseline"
            added["cloud_followup_baseline"] += 1
        elif method == "input_graph":
            assignments[row["experiment_id"]] = "cloud_followup_validation"
            added["cloud_followup_validation"] += 1
        elif method == "bayesian_signed_rank":
            assignments[row["experiment_id"]] = "cloud_postprocess"
            added["cloud_postprocess"] += 1
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(assignments, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"assignments": len(assignments), "added": added}, indent=2))


if __name__ == "__main__":
    main()
