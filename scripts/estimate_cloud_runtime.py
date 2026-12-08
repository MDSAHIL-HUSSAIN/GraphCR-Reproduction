from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "results" / "benchmarks" / "cloud_worker_benchmark.json"
OUTPUT = ROOT / "results" / "benchmarks" / "cloud_remaining_runtime_estimate.json"
LOCAL_REFERENCE = {
    "dexter_c0": (500, 199.1325798034668),
    "dexter_c50": (1000, 59.94635057449341),
    "dexter_c100": (1000, 54.72282552719116),
    "musicbrainz": (1000, 87.96824598312378),
    "wdc": (1000, 34.45138740539551),
}
KAGGLE_REFERENCE_SECONDS = {
    "dexter_c0": 1343.87, "dexter_c50": 126.0, "dexter_c100": 238.8,
    "musicbrainz": 136.2, "wdc": 114.6,
}
PAPER_BUDGET_2000_RANGE_SECONDS = {
    "dexter_c0": [479.36, 572.23], "dexter_c50": [96.04, 138.75],
    "dexter_c100": [111.37, 150.55], "musicbrainz": [48.17, 89.16], "wdc": [17.96, 17.96],
}
HOURLY_USD = 12 * 0.03319155 + 64 * 0.004446


def positive_seconds(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def predicted_local_seconds(row: dict) -> float | None:
    if row.get("baseline_method") != "graphcr" or row.get("dataset") not in LOCAL_REFERENCE:
        return None
    budget = positive_seconds(row.get("labeling_budget"))
    if budget is None:
        return None
    reference_budget, reference_seconds = LOCAL_REFERENCE[row["dataset"]]
    return positive_seconds(reference_seconds * (budget / reference_budget))


def timing_ratio(row: dict, record: dict) -> tuple[float | None, str | None]:
    if row.get("baseline_method") != "graphcr":
        return None, "auxiliary_observation"
    prediction = predicted_local_seconds(row)
    if prediction is None:
        return None, "invalid_prediction"
    if record.get("elapsed_seconds") is None:
        return None, "missing_elapsed_seconds"
    elapsed = positive_seconds(record["elapsed_seconds"])
    if elapsed is None:
        return None, "invalid_elapsed_seconds"
    ratio = positive_seconds(elapsed / prediction)
    return (ratio, None) if ratio is not None else (None, "invalid_ratio")


def main() -> None:
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8")) if BENCHMARK.exists() else None
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    rows = {row["experiment_id"]: row for row in manifest["experiments"]}
    assignments = json.loads((ROOT / "configs" / "execution_assignments.json").read_text(encoding="utf-8"))
    completed = {
        path.stem for root in (ROOT / "results" / "local" / "shards", ROOT / "results" / "cloud" / "shards")
        for path in root.glob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("execution_status") == "completed"
    }
    observed_ratios: dict[str, list[float]] = defaultdict(list)
    observations = []
    excluded = Counter()
    for root in (ROOT / "results" / "cloud" / "validation", ROOT / "results" / "cloud" / "shards"):
        for path in root.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("execution_status") != "completed" or path.stem not in rows:
                continue
            row = rows[path.stem]
            ratio, reason = timing_ratio(row, record)
            if reason is not None:
                excluded[reason] += 1
                continue
            observed_ratios[row["dataset"]].append(ratio)
            observations.append({"experiment_id": path.stem, "dataset": record["dataset"],
                                 "elapsed_seconds": record["elapsed_seconds"], "cloud_to_local_runtime_ratio": ratio})
    dataset_ratio = {dataset: statistics.median(values) for dataset, values in observed_ratios.items()}
    ratios = [value for values in observed_ratios.values() for value in values]
    global_ratio = statistics.median(ratios) if ratios else 1.0
    pending = [row for row in rows.values() if row["status"] == "pending"
               and row.get("baseline_method") == "graphcr"
               and assignments.get(row["experiment_id"]) == "cloud"
               and row["experiment_id"] not in completed]
    serial_by_dataset: dict[str, float] = defaultdict(float)
    count_by_dataset: dict[str, int] = defaultdict(int)
    unestimated = []
    for row in pending:
        prediction = predicted_local_seconds(row)
        if prediction is None:
            unestimated.append(row["experiment_id"])
            continue
        serial_by_dataset[row["dataset"]] += prediction
        count_by_dataset[row["dataset"]] += 1
    by_dataset = {
        dataset: {
            "remaining_experiments": count_by_dataset[dataset],
            "measured_cloud_to_local_runtime_ratio_median": dataset_ratio.get(dataset, global_ratio),
            "estimated_cloud_worker_hours": seconds * dataset_ratio.get(dataset, global_ratio) / 3600,
            "estimated_elapsed_hours_at_12_dynamic_workers": seconds * dataset_ratio.get(dataset, global_ratio) / 12 / 3600,
            "local_serial_equivalent_hours": seconds / 3600,
            "observed_kaggle_reference_seconds": KAGGLE_REFERENCE_SECONDS[dataset],
            "paper_budget_2000_seconds_range": PAPER_BUDGET_2000_RANGE_SECONDS[dataset],
        }
        for dataset, seconds in sorted(serial_by_dataset.items())
    }
    estimated_graphcr_hours = sum(
        seconds * dataset_ratio.get(dataset, global_ratio)
        for dataset, seconds in serial_by_dataset.items()
    ) / 12 / 3600
    followup_baseline_ids = {key for key, value in assignments.items() if value == "cloud_followup_baseline"}
    remaining_followup_baselines = len(followup_baseline_ids - completed)
    validation_ids = {key for key, value in assignments.items() if value == "cloud_followup_validation"}
    remaining_validations = len(validation_ids - completed)
    baseline_progress_path = ROOT / "results" / "cloud" / "baseline_progress.json"
    baseline_progress = (
        json.loads(baseline_progress_path.read_text(encoding="utf-8"))
        if baseline_progress_path.exists() else {}
    )
    baseline_times = []
    for key in followup_baseline_ids & completed:
        path = ROOT / "results" / "cloud" / "shards" / f"{key}.json"
        if path.exists():
            elapsed = positive_seconds(json.loads(path.read_text(encoding="utf-8")).get("elapsed_seconds"))
            if elapsed is not None:
                baseline_times.append(elapsed)
    baseline_seconds = statistics.median(baseline_times) if baseline_times else 1.3
    now = time.time()
    long_running_baselines = [
        key for key, state in baseline_progress.get("running", {}).items()
        if key not in completed and (started := positive_seconds(state.get("started_utc"))) is not None
        and now - started > baseline_seconds
    ]
    postprocessing_pending = any(value == "cloud_postprocess" for value in assignments.values()) and not (
        (ROOT / "results" / "aggregated" / "paper_results.csv").exists()
        and (ROOT / "results" / "comparisons" / "e06_status.json").exists()
        and not (pending or remaining_followup_baselines or remaining_validations)
    )
    postprocessing_seconds_allowance = 300 if postprocessing_pending else 0
    followup_hours = (
        remaining_followup_baselines * baseline_seconds / min(12, max(1, remaining_followup_baselines))
        + postprocessing_seconds_allowance
    ) / 3600
    estimated_hours = None if unestimated or long_running_baselines else estimated_graphcr_hours + followup_hours
    if benchmark:
        aggregate = {
            "status": "complete",
            "elapsed_seconds": benchmark["elapsed_seconds"],
            "experiments_per_hour": benchmark["experiments_per_hour"],
            "successful_experiments": benchmark["successful_experiments"],
        }
    else:
        benchmark_ids = {path.stem for path in (ROOT / "logs" / "cloud" / "benchmark_12_workers").glob("*.log")}
        benchmark_records = [json.loads((ROOT / "results" / "cloud" / "shards" / f"{key}.json").read_text(encoding="utf-8"))
                             for key in benchmark_ids if (ROOT / "results" / "cloud" / "shards" / f"{key}.json").exists()]
        completed_benchmark = [item for item in benchmark_records if item.get("execution_status") == "completed"]
        earliest = min((item["execution_started_utc"] for item in benchmark_records), default=time.time())
        partial_elapsed = max(1.0, time.time() - earliest)
        aggregate = {
            "status": "partial_nonblocking_snapshot",
            "elapsed_seconds_so_far": partial_elapsed,
            "completed_experiments": len(completed_benchmark),
            "completed_experiments_per_hour_lower_bound": len(completed_benchmark) * 3600 / partial_elapsed,
            "note": "Three healthy stress workers continue; this snapshot does not wait for their batch report.",
        }
    report = {
        "method": "Configuration-specific local reference runtime scaled by labeling budget and the measured median cloud/local runtime ratio for each dataset, summed as worker-hours and divided across 12 dynamically scheduled single-thread workers.",
        "remaining_cloud_experiments": len(pending) + remaining_followup_baselines + remaining_validations
        + int(postprocessing_pending),
        "remaining_graphcr_experiments": len(pending),
        "excluded_graphcr_timing_observations": dict(excluded),
        "cloud_ratio_basis": "observed median" if ratios else "unscaled local reference",
        "unestimated_graphcr_ids": unestimated,
        "long_running_baseline_ids_without_eta": long_running_baselines,
        "cloud_timing_observations": len(observations),
        "aggregate_throughput_snapshot": aggregate,
        "estimated_remaining_cloud_hours": estimated_hours,
        "estimated_remaining_graphcr_hours": estimated_graphcr_hours,
        "estimated_followup_hours": followup_hours,
        "followup_scope": {
            "remaining_official_louvain_experiments": remaining_followup_baselines,
            "baseline_worker_seconds_median_or_default": baseline_seconds,
            "postprocessing_allowance_seconds": postprocessing_seconds_allowance,
            "remaining_e01_validations": remaining_validations,
        },
        "estimated_completion_utc_epoch": None if estimated_hours is None else now + estimated_hours * 3600,
        "estimated_remaining_cost_usd_before_credits_disk_tax": None if estimated_hours is None else estimated_hours * HOURLY_USD,
        "authorized_24h_compute_ceiling_usd_before_credits_disk_tax": 24 * HOURLY_USD,
        "on_demand_hourly_compute_usd": HOURLY_USD,
        "pricing_basis": "Google Cloud us-central1 E2 custom on-demand list rates: $0.03319155/vCPU-hour and $0.004446/GiB-hour.",
        "by_dataset": by_dataset,
        "observations": observations,
        "combined_local_and_kaggle": {
            "pending_kaggle_assignments": sum(value == "kaggle" for value in assignments.values()),
            "estimate": "Cloud-only for pending canonical work because Kaggle currently owns no pending IDs.",
        },
        "limitations": [
            "Runtime still varies by feature combination and selection strategy beyond labeling-budget scaling.",
            "The estimate is recalibrated from a deliberately expensive mixed benchmark and is therefore not optimistic.",
            "Billing credits and taxes are not available reliably through the gcloud CLI and are not subtracted.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(OUTPUT)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
