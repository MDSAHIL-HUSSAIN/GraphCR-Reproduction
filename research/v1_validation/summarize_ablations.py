"""Independently re-score cached V1 ablations and publish compact tables."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean, stdev

from research.v1_validation.ablation_inputs import independent_metrics, jobs, load_gold
from research.v1_validation.schedule import digest, read, save
from run_confirmation import load_gzip, validate_index
from run_experiments import hash_value


@lru_cache(maxsize=13)
def gold(graph):
    return load_gold(jobs()[graph + "_41"])


def summarize(rows):
    gains = [r["gain_over_a1_pp"] for r in rows]
    gain_original = [r["gain_over_a0_pp"] for r in rows]
    return {
        "n": len(rows), "mean_f1": mean(r["f1"] for r in rows),
        "mean_precision": mean(r["precision"] for r in rows),
        "mean_recall": mean(r["recall"] for r in rows),
        "mean_gain_over_a0_pp": mean(gain_original), "mean_gain_over_a1_pp": mean(gains),
        "sd_gain_over_a1_pp": stdev(gains) if len(gains) > 1 else 0,
        "worst_gain_over_a1_pp": min(gains),
        "wins_ties_losses_vs_a1": [sum(g > 1e-10 for g in gains),
                                  sum(abs(g) <= 1e-10 for g in gains),
                                  sum(g < -1e-10 for g in gains)],
        "candidate_evaluations": sum(r["candidate_evaluations"] for r in rows),
        "replay_seconds": sum(r["replay_seconds"] for r in rows),
    }


def collect(input_path, report_dir):
    eligible = {name: job for name, job in jobs().items() if job["config"]["seed"] != 31}
    rows, receipts = [], {}
    for name, job in sorted(eligible.items()):
        folder = input_path / name
        source = folder / "result.json"
        result = read(source)
        if (result["id"] != name or result["config_hash"] != job["config_hash"] or
                result["input"]["observed_input_sha256"] != job["input_graph_checksum"] or
                result["additional_oracle_queries"] != 0 or result["oracle_labels"] != 2000):
            raise ValueError(f"Invalid frozen job linkage or oracle budget for {name}")
        validate_index(folder, hash_value({"source": result["implementation"], "config": job["config_hash"],
                                           "input": result["input"]}))
        receipts[name] = {"path": f"research/v1_validation/results/ablation/{name}/result.json",
                          "sha256": digest(source), "bytes": source.stat().st_size,
                          "artifact_index_sha256": digest(folder / "index.json")}
        graphs_truth = gold(name.rsplit("_", 1)[0])
        old, robust = (result["frozen"][arm] for arm in ("graphcr", "robust"))
        for arm, item in {"A0": {"metrics": old}, **result["controls"], **result["variants"]}.items():
            claimed = item["metrics"]
            if arm in result["variants"]:
                score = independent_metrics(load_gzip(folder / f"{arm}.partition.json.gz"), graphs_truth)
                if any(abs(score[key] - claimed[key]) > 1e-12 for key in score):
                    raise ValueError(f"Independent re-score mismatch for {name}/{arm}")
            search, audit = item.get("search", {}), item.get("operation_audit", {})
            row = {
                "id": name, "dataset": result["dataset"], "threshold": result["threshold"],
                "seed": result["seed"], "arm": arm, **{k: claimed[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
                "gain_over_a0_pp": 100 * (claimed["f1"] - old["f1"]),
                "gain_over_a1_pp": 100 * (claimed["f1"] - robust["f1"]),
                "oracle_labels": result["oracle_labels"], "additional_queries": 0,
                "replay_seconds": search.get("seconds", 0.0),
                "cpu_seconds": search.get("cpu_seconds", 0.0),
                "worker_peak_ram_bytes": result["peak_worker_rss_bytes"],
                "candidate_evaluations": search.get("candidate_evaluations", 0),
                "search": search, "operation_audit": audit,
            }
            rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        for key in (row["arm"], f"{row['arm']}/{row['dataset']}", f"{row['arm']}/seed-{row['seed']}"):
            groups[key].append(row)
    summary = {key: summarize(group) for key, group in sorted(groups.items())}
    report_dir.mkdir(parents=True, exist_ok=True)
    prefix = report_dir / "V1_COMPLETE_ABLATION_STUDY"
    save(prefix.with_suffix(".json"), {"graph_seed_jobs": len(eligible),
                                       "new_variants": 4 * len(eligible),
                                       "results": rows, "by_arm_dataset_and_seed": summary,
                                       "artifact_locations": receipts})
    columns = [key for key in rows[0] if key not in {"search", "operation_audit"}]
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    definitions = {
        "A0": "Original GraphCR", "A1": "Frozen robust V1", "A2": "Frozen single-model V1",
        "A3": "Expected pairwise agreement objective", "A4": "Simple local partition proposals",
        "A5": "Mean-model acceptance gate", "A6": "Size-stratified random region screening",
    }
    lines = ["# Frozen V1 component ablation study", "",
             "All 39 repeated-seed graph-and-seed jobs passed archive linkage and output checksum checks. "
             "The 156 new partitions were independently rescored. The paired comparators use the same "
             "frozen classifiers, regions and 2,000 downstream oracle labels. Additional queries were zero.",
             "", "| Arm | Mean F1 | Gain vs GraphCR (pp) | Gain vs robust V1 (pp) | Worst vs V1 (pp) | W/T/L vs V1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, label in definitions.items():
        item = summary[arm]
        wtl = "/".join(map(str, item["wins_ties_losses_vs_a1"]))
        lines.append(f"| {arm} {label} | {100*item['mean_f1']:.4f}% | "
                     f"{item['mean_gain_over_a0_pp']:+.4f} | {item['mean_gain_over_a1_pp']:+.4f} | "
                     f"{item['worst_gain_over_a1_pp']:+.4f} | {wtl} |")
    lines.extend(["", "## Interpretation", "",
                  "A3 measures the effect of replacing the paired F1 objective with expected pairwise agreement. "
                  "A4 varies the proposal bank while preserving archived simulated truths and caps proposal counts by frozen bank size. "
                  "A5 holds the worst-model ranking fixed and relaxes its acceptance gate. "
                  "A6 uses deterministic random selection matched within size and bank strata. Candidate counts can differ due to early termination.",
                  "", "All means are unweighted over related configurations and seeds. "
                  "The three repeated seeds and graph thresholds do not constitute independent corpora. "
                  "WDC is a fixed reconstructed input with 1,000 upstream labels and gold-conditioned eligibility.",
                  "", "The 13 seed-31 archives contain outcomes and ledgers but omit the original probabilities and refinement regions. "
                  "The 52 matched seed-31 ablation evaluations therefore remain unavailable.",
                  "", "See the [prespecified controls](../v1_validation/ablation.md), "
                  "[per-job results](V1_COMPLETE_ABLATION_STUDY.csv), and "
                  "[search and operation audits](V1_COMPLETE_ABLATION_STUDY.json). "
                  "Stage times describe cached replay. Peak RAM is per graph job.",
                  ""])
    prefix.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({arm: summary[arm] for arm in definitions}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("research/reports"))
    opts = parser.parse_args()
    collect(opts.out, opts.reports)
