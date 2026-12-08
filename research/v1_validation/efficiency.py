"""Build throughput and scaling diagnostics from verified frozen V1 artifacts."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter, process_time

from .ablation_inputs import ARTIFACT_ROOT, ROOT, load_inputs, same_groups
from .sensitivity import process_peak_bytes, read, save

CONF = Path("research/confirmation_runs")
HEADINGS = {
    "input": "Input",
    "feature_generation": "Filtering and features",
    "active_learning": "Active learning",
    "classifier_training": "Classifier fit and search",
    "cluster_resolution_and_predictions": "GraphCR resolution and predictions",
}


def largest_bank_region(path):
    max_records = bank_count = 0
    with gzip.open(path, "rt", encoding="utf-8") as logfile:
        for line in logfile:
            if '"kind": "bank"' in line or '"kind":"bank"' in line:
                row = json.loads(line)
                max_records = max(max_records, len(row["partitions"][0]))
                bank_count += 1
    return max_records, bank_count


def historical():
    analysis = read(ARTIFACT_ROOT / CONF / "confirmation_analysis.json")
    details = []
    for row in analysis["rows"]:
        graph_id = row["id"]
        archived = ARTIFACT_ROOT / CONF / "results" / graph_id
        audit = read(archived / "audit.json")
        observed = analysis["runtime"]["worker_history"][graph_id]
        robust = row["refinement"]["robust"]
        single = row["refinement"]["single_model"]
        size, banks = largest_bank_region(archived / "robust" / "bank_and_scores.jsonl.gz")
        if (audit["status"] != "verified" or audit["arms"] != row["arms"]
                or banks != robust["capture_counts"]["banks"]):
            raise ValueError(f"Historical audit or bank count does not agree for {graph_id}")
        stages = row["learning"]["stage_seconds_excluding_capture_io"]
        detail = {
            "graph_id": graph_id, "dataset": row["dataset"], "threshold": row["threshold"],
            "seed": row["seed"], "records": audit["records"], "input_edge_rows": audit["input_edge_rows"],
            "largest_bank_region_records": max(size, 1 if audit["records"] else 0),
            "regions": robust["regions"], "disputed_regions": robust["disputed_regions"],
            "banks": banks, "candidate_scores": robust["capture_counts"]["evaluated_candidates"],
            "accepted_repairs": robust["capture_counts"]["accepted_operations"],
            "robust_seconds": robust["seconds_excluding_capture_write"],
            "single_seconds": single["seconds_excluding_capture_write"],
            "robust_capture_write_seconds": robust["seconds_including_capture"] - robust["seconds_excluding_capture_write"],
            "single_capture_write_seconds": single["seconds_including_capture"] - single["seconds_excluding_capture_write"],
            "common_path_seconds": sum(stages.values()), "worker_elapsed_seconds": observed["elapsed_seconds"],
            "sampled_tree_peak_rss_gib": observed["peak_rss_gib"],
            "additional_oracle_labels": audit["oracle"]["additional_refinement_queries"],
            "delta_f1_pp": 100 * (audit["arms"]["robust"]["f1"] - audit["arms"]["graphcr"]["f1"]),
            **{key + "_seconds": value for key, value in stages.items()},
        }
        detail["robust_overhead_pct"] = 100 * detail["robust_seconds"] / detail["common_path_seconds"]
        details.append(detail)
    return analysis["runtime"], details


def plot(rows, runtime, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("input_edge_rows", "robust_seconds", "Observed input graph rows", "V1 runtime (s)", True, True),
        ("largest_bank_region_records", "robust_seconds", "Largest region in a candidate bank (records)", "V1 runtime (s)", True, True),
        ("candidate_scores", "robust_seconds", "Candidate objective evaluations", "V1 runtime (s)", True, True),
        ("input_edge_rows", "sampled_tree_peak_rss_gib", "Observed input graph rows", "Sampled peak worker-tree RSS (GiB)", True, False),
        ("single_seconds", "robust_seconds", "Single-model replay (s)", "Robust replay (s)", True, True),
        ("robust_seconds", "delta_f1_pp", "Incremental V1 runtime (s)", "Paired V1 gain (percentage points)", True, False),
        ("robust_overhead_pct", "delta_f1_pp", "V1 overhead over baseline path (%)", "Paired V1 gain (percentage points)", False, False),
    )
    figure, axes = plt.subplots(3, 3, figsize=(13, 10.5), layout="constrained")
    styles = {"dexter_c0": ("#006d77", "o"), "dexter_c50": ("#457b9d", "s"),
              "dexter_c100": ("#5a189a", "D"), "musicbrainz": ("#af4e00", "^"),
              "wdc": ("#4d6b26", "v")}
    for axis, (x, y, x_label, y_label, scale_x, scale_y) in zip(axes.flat, panels):
        for dataset, (color, marker) in styles.items():
            matched = [row for row in rows if row["dataset"] == dataset]
            axis.scatter([row[x] for row in matched], [row[y] for row in matched], s=21, alpha=0.8,
                         color=color, marker=marker, label=dataset)
        if scale_x:
            axis.set_xscale("log")
        if scale_y:
            axis.set_yscale("log")
        if x == "single_seconds":
            both = [row[k] for row in rows for k in ("single_seconds", "robust_seconds")]
            axis.plot([min(both), max(both)], [min(both), max(both)], color="#999999", lw=1, ls="--")
        axis.set(xlabel=x_label, ylabel=y_label)
        axis.grid(alpha=0.2)
    axis = axes.flat[7]
    labels = [*HEADINGS.values(), "V1 robust"]
    totals = [runtime["baseline_stage_sum_seconds"][stage] for stage in HEADINGS]
    totals.append(runtime["refinement"]["robust"]["seconds_excluding_capture_write"])
    axis.barh(labels[::-1], [n / 60 for n in totals[::-1]], color="#457b9d")
    axis.set_xlabel("Summed elapsed time (min)")
    axis = axes.flat[8]
    axis.bar(["GraphCR reused\nlabels", "V1 additional\nlabels"],
             [2000, max(row["additional_oracle_labels"] for row in rows)], color="#006d77")
    axis.set_ylabel("Downstream labels per graph-and-seed job")
    axis.legend(handles=axes.flat[0].get_legend_handles_labels()[0],
                labels=list(styles), bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    figure.suptitle("GraphCR V1 historical execution and scaling")
    figure.savefig(out / "v1_efficiency.pdf")
    figure.savefig(out / "v1_efficiency.png", dpi=240)
    plt.close(figure)


def report(runtime, rows, out):
    robust = runtime["refinement"]["robust"]
    single = runtime["refinement"]["single_model"]
    maximum = max(rows, key=lambda row: row["largest_bank_region_records"])
    stage_table = "\n".join(
        f"| {HEADINGS[name]} | {runtime['baseline_stage_sum_seconds'][name]:,.2f} |"
        for name in HEADINGS
    )
    corpus_table = "\n".join(
        "| {} | {} | {:,.0f} | {:,.0f} | {:.2f} | {:.2f} |".format(
            name, len(matched), max(row["records"] for row in matched),
            max(row["largest_bank_region_records"] for row in matched),
            median(row["robust_seconds"] for row in matched),
            max(row["sampled_tree_peak_rss_gib"] for row in matched),
        )
        for name in sorted({row["dataset"] for row in rows})
        if (matched := [row for row in rows if row["dataset"] == name])
    )
    text = f"""# Frozen V1 runtime, memory and observed scalability

## Historical matched observations

The 39 frozen runs used the same inputs, oracle ledger and upstream model for the paired arms. They ran on Windows under a memory-aware parallel scheduler. The stage totals sum elapsed times inside workers. They are distinct from the {runtime['elapsed_wall_seconds_at_analysis_start']:,.2f} seconds of campaign wall time measured through the start of analysis. Upstream stage timing subtracts measured capture I/O. CPU spent instrumenting the code and parallel contention are still present.

| Shared stage | Summed elapsed (s) |
|---|---:|
{stage_table}
| Shared stage total | {runtime['baseline_sum_seconds']:,.2f} |
| Single-model V1, capture writes excluded | {single['seconds_excluding_capture_write']:,.2f} |
| Robust V1, capture writes excluded | {robust['seconds_excluding_capture_write']:,.2f} |
| Single-model V1, capture writes included | {single['seconds_including_capture']:,.2f} |
| Robust V1, capture writes included | {robust['seconds_including_capture']:,.2f} |

Robust V1 adds {robust['overhead_percent_excluding_capture_write']:.2f}% relative to the recorded common path. The single-model arm adds {single['overhead_percent_excluding_capture_write']:.2f}%. Each arm evaluated {robust['candidate_scores']:,} alternatives across its actual sweeps. The robust arm accepted {robust['accepted_repairs']:,} replacements, compared with {single['accepted_repairs']:,} in the single-model arm. The single criterion takes one model's mean but still constructs and scores the other models; it saves little compute in the existing implementation. Independent audit and other artifact-writing effects are not separable from the residual campaign timers.

Seed 31 is an earlier development campaign. It recorded 52.27 seconds of robust refinement over 13 configurations, a 1.33% increment over its recorded common path. Those totals use different instrumentation and concurrency and should be reported separately.

## Region sizes and memory

| Variant | Verified jobs | Maximum records in graph | Maximum region with a bank | Median robust time (s) | Highest sampled process-tree RSS (GiB) |
|---|---:|---:|---:|---:|---:|
{corpus_table}

The largest region with a recorded bank contained {maximum['largest_bank_region_records']:,} records in `{maximum['graph_id']}`. Historical RSS is a sampled high-water mark for the whole worker process tree, including GraphCR. It is neither an exact hardware maximum nor a V1-only footprint. Graph size, candidate count and region size are covariates. Thresholds and seeds share underlying records, so these plots describe observed scaling within this workload.

V1 required zero additional oracle labels. GraphCR used 2,000 unique downstream labels per job. The reconstructed WDC input separately used 1,000 upstream labels and gold-conditioned eligibility.

[Per-job data](../v1_validation/efficiency_artifacts/historical_runtime.csv) · [Figures](../v1_validation/efficiency_artifacts/v1_efficiency.pdf) · [Complexity bounds](V1_COMPUTATIONAL_COMPLEXITY.md)
"""
    out.write_text(text, encoding="utf-8")


def pilot(graph_id, repetitions):
    import platform
    import sys

    import partition_refinement as frozen
    from graphcr_incumbent import incumbent_partition

    from .ablation_inputs import frozen_options

    data = load_inputs(graph_id)
    opts = frozen_options(data.job)
    seed = data.job["config"]["seed"]
    recorded = {key: [] for key in ("incumbent_materialization", "single_model", "robust")}
    for index in range(repetitions):
        order = ("incumbent_materialization", "single_model", "robust")
        if index % 2:
            order = order[1:][::-1] + order[:1]
        for arm in order:
            start_wall, start_cpu = perf_counter(), process_time()
            if arm == "incumbent_materialization":
                partition = incumbent_partition(data.regions)
            else:
                partition, _ = frozen.refine(data.regions, seed, **opts,
                                             criterion="single" if arm == "single_model" else "robust")
            recorded[arm].append({"wall_seconds": perf_counter() - start_wall,
                                  "cpu_seconds": process_time() - start_cpu})
            expected = data.partitions["graphcr" if arm == "incumbent_materialization" else arm]
            if not same_groups(partition, expected):
                raise ValueError("Controlled replay did not reproduce the archived partition")
    return {
        "graph_id": graph_id, "repetitions": repetitions, "recorded": recorded,
        "process_peak_rss_bytes": process_peak_bytes(), "cpu_platform": platform.platform(),
        "python": sys.version, "input_provenance": data.provenance,
        "scope": "Single-worker downstream replay on preloaded inputs. Incumbent materialization is not end-to-end GraphCR.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "efficiency_artifacts")
    parser.add_argument("--report", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--historical", action="store_true")
    operation.add_argument("--pilot")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.historical:
        runtime, rows = historical()
        with (args.out / "historical_runtime.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save(args.out / "historical_runtime.json", {"runs": len(rows), "rows": rows,
                                                    "mean_incremental_v1_seconds": mean(row["robust_seconds"] for row in rows)})
        plot(rows, runtime, args.out)
        if args.report:
            report(runtime, rows, args.report)
    else:
        save(args.out / f"timing_pilot_{args.pilot}.json", pilot(args.pilot, args.repetitions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
