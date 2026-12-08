"""Audit and summarize completed independent-benchmark results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import run as benchmark


def audit_row(run_dir, data_dir, dataset, seed):
    result = benchmark.load(run_dir / "result.json")
    if result["dataset"] != dataset or result["seed"] != seed:
        raise ValueError(f"Dataset and seed do not match {run_dir}")
    job, oracle = result["job"], result["oracle"]
    rows = []
    for arm, recalculated, baseline, label_count in benchmark.audit_result(run_dir, result, data_dir):
        rows.append({
            "dataset": dataset, "seed": seed, "arm": arm,
            "git_commit": job["git_commit"], "config_hash": job["config_hash"],
            **{key: recalculated[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1",
                                                   "records", "predicted_clusters")},
            "f1_gain_pp": 100 * (recalculated["f1"] - baseline["f1"]),
            "unique_downstream_labels": label_count,
            "refinement_calls": oracle["refinement_calls"],
            "raw_recall_ceiling": result["baseline_graph_ceiling"]["recall_ceiling"],
            "filtered_recall_ceiling": result["learning"]["filtered_component_ceiling"]["recall_ceiling"],
            "learning_seconds": result["learning"]["elapsed_seconds_including_capture"],
            "refinement_seconds": result["refinement"].get(arm, {}).get("seconds_excluding_capture_write", 0.0),
            "job_wall_seconds": result["wall_seconds"],
            "job_peak_rss_bytes": result["peak_rss_bytes"],
        })
    return rows


def summarize(results, data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    entries, missing, invalid = [], [], []
    for dataset in benchmark.PROTOCOL["datasets"]:
        for seed in benchmark.PROTOCOL["seeds"]:
            directory = results / f"{dataset}_{seed}"
            if not (directory / "result.json").exists():
                missing.append(directory.name)
                continue
            try:
                entries.extend(audit_row(directory, data_dir, dataset, seed))
            except (KeyError, OSError, ValueError) as error:
                invalid.append({"id": directory.name, "audit_error": str(error)})
    summary = {}
    for dataset in benchmark.PROTOCOL["datasets"]:
        for arm in benchmark.ARMS:
            subset = [row for row in entries if row["dataset"] == dataset and row["arm"] == arm]
            gains = [row["f1_gain_pp"] for row in subset]
            if subset:
                summary[f"{dataset}/{arm}"] = {
                    "n": len(subset), "mean_f1": mean(row["f1"] for row in subset),
                    "mean_gain_pp": mean(gains), "gain_sd_pp": stdev(gains) if len(gains) > 1 else None,
                    "wins_ties_losses": [sum(g > 1e-10 for g in gains), sum(abs(g) <= 1e-10 for g in gains),
                                         sum(g < -1e-10 for g in gains)],
                }
    benchmark.save(output / "summary.json", {"completed_jobs": len(entries) // len(benchmark.ARMS),
                                              "missing": missing, "invalid": invalid, "summary": summary,
                                              "partitions": entries})
    if entries:
        table = output / "comparison.csv"
        temp = table.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=entries[0])
            writer.writeheader()
            writer.writerows(entries)
        temp.replace(table)
    lines = [
        "# Independent benchmark results",
        "",
        f"Independently audited jobs completed: {len(entries) // len(benchmark.ARMS)} of 8.",
        "",
        "| Dataset | Arm | Seeds | Mean F1 (%) | Mean paired gain (pp) | Paired gain SD (pp) | W/T/L |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for key, values in summary.items():
        dataset, arm = key.split("/")
        spread = values["gain_sd_pp"]
        deviation = f"{spread:.6f}" if spread is not None else "—"
        wtl = "/".join(map(str, values["wins_ties_losses"]))
        lines.append(
            f"| {dataset} | {arm} | {values['n']} | {100 * values['mean_f1']:.6f} | "
            f"{values['mean_gain_pp']:+.6f} | {deviation} | {wtl} |"
        )
    lines += [
        "",
        "Seed repetitions share a corpus and graph. Interpret results within each corpus.",
        "",
        f"Missing jobs: {', '.join(missing) if missing else 'none'}.",
        f"Invalid audit jobs: {', '.join(row['id'] for row in invalid) if invalid else 'none'}.",
    ]
    markdown = output / "benchmark_results.md"
    temporary_markdown = markdown.with_suffix(".tmp")
    temporary_markdown.write_bytes((chr(10).join(lines) + chr(10)).encode("utf-8"))
    temporary_markdown.replace(markdown)
    return int(bool(missing or invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--data-dir", default=benchmark.DATA, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return summarize(args.results, args.data_dir, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
