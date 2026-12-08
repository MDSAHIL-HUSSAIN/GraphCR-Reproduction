from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create disjoint local/Kaggle assignments by canonical ID")
    parser.add_argument("--manifest", default="configs/experiment_manifest_audited.yaml")
    parser.add_argument("--kaggle-ids", help="Optional text file containing one canonical experiment ID per line")
    parser.add_argument("--output", default="configs/execution_assignments.json")
    args = parser.parse_args()
    manifest = yaml.safe_load((ROOT / args.manifest).read_text(encoding="utf-8"))
    kaggle = set()
    if args.kaggle_ids:
        kaggle = {line.strip() for line in (ROOT / args.kaggle_ids).read_text(encoding="utf-8").splitlines() if line.strip()}
    eligible = {item["experiment_id"] for item in manifest["experiments"]
                if item["status"] == "pending" and item.get("baseline_method") == "graphcr"}
    unknown = kaggle - eligible
    if unknown:
        raise SystemExit(f"Kaggle assignment contains ineligible IDs: {sorted(unknown)[:10]}")
    assignments = {item: ("kaggle" if item in kaggle else "local") for item in sorted(eligible)}
    destination = ROOT / args.output
    destination.write_text(json.dumps(assignments, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"local": sum(v == "local" for v in assignments.values()),
                      "kaggle": sum(v == "kaggle" for v in assignments.values()), "output": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
