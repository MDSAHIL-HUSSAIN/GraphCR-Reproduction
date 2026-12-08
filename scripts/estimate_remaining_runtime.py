from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
bench = json.loads((ROOT / "results" / "benchmarks" / "local_worker_benchmark.json").read_text(encoding="utf-8"))

observed = {
    "dexter_c0": {"seconds": 199.1325798034668, "budget": 500},
    "dexter_c50": {"seconds": 59.94635057449341, "budget": 1000},
    "dexter_c100": {"seconds": 54.72282552719116, "budget": 1000},
    "musicbrainz": {"seconds": 87.96824598312378, "budget": 1000},
    "wdc": {"seconds": 34.45138740539551, "budget": 1000},
}
paper_budget_2000_seconds = {
    "dexter_c0": [479.36, 572.23], "dexter_c50": [96.04, 138.75],
    "dexter_c100": [111.37, 150.55], "musicbrainz": [48.17, 89.16], "wdc": [17.96, 17.96],
}
kaggle_observed_seconds = {
    "dexter_c0": 1343.87, "dexter_c50": 126.0, "dexter_c100": 238.8,
    "musicbrainz": 136.2, "wdc": 114.6,
}

eligible = [item for item in manifest["experiments"] if item["status"] == "pending" and item.get("baseline_method") == "graphcr"]
already_done = {path.stem for path in (ROOT / "results" / "local" / "shards").glob("*.json")
                if json.loads(path.read_text(encoding="utf-8")).get("execution_status") == "completed"}
eligible = [item for item in eligible if item["experiment_id"] not in already_done]

by_dataset = defaultdict(lambda: {"experiments": 0, "estimated_seconds": 0.0})
by_group = defaultdict(lambda: {"canonical_experiments": 0, "estimated_seconds": 0.0})
total_seconds = 0.0
for item in eligible:
    model = observed[item["dataset"]]
    estimate = model["seconds"] * max(0.25, item["labeling_budget"] / model["budget"])
    by_dataset[item["dataset"]]["experiments"] += 1
    by_dataset[item["dataset"]]["estimated_seconds"] += estimate
    total_seconds += estimate
    for group in {target["group"] for target in item.get("paper_targets", [])}:
        by_group[group]["canonical_experiments"] += 1
        by_group[group]["estimated_seconds"] += estimate

def finish(mapping):
    return {key: {**value, "estimated_hours": value["estimated_seconds"] / 3600} for key, value in sorted(mapping.items())}

report = {
    "method": "Measured local full-dataset runtime scaled linearly by labeling budget; single-worker estimate, not a core-count projection.",
    "remaining_graphcr_experiments": len(eligible),
    "local_workers": 1,
    "estimated_total_hours_local": total_seconds / 3600,
    "estimated_completion_days_continuous": total_seconds / 86400,
    "by_dataset": finish(by_dataset),
    "by_paper_group": finish(by_group),
    "observed_local_reference": observed,
    "observed_kaggle_reference_seconds": kaggle_observed_seconds,
    "paper_budget_2000_seconds_range": paper_budget_2000_seconds,
    "combined_local_and_kaggle": {
        "currently_assigned_kaggle_experiments": 0,
        "estimate": "Same as local-only until canonical IDs are explicitly reserved for Kaggle.",
    },
    "limitations": [
        "Runtime scaling with labeling budget is approximate and will be recalibrated from completed shards.",
        "Feature configurations can change preprocessing cost; estimates intentionally do not claim core-linear speedup.",
        "Blocked unpublished feature definitions and missing official baseline implementations are excluded.",
    ],
}
destination = ROOT / "results" / "benchmarks" / "remaining_runtime_estimate.json"
destination.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(report, indent=2))
