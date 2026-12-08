"""Independent pair-count validation and descriptive analysis of confirmation runs."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import combinations
import json
import math
import os
from statistics import mean, median, stdev

from reports.audit_partition_refinement import (counts_to_metrics, dataset_files, filter_scope,
                                                gold_pairs, wdc_supervision)
from run_confirmation import ARMS, OUT, REPORT, ROOT, SEEDS, complete, folders, load, load_gzip, save


def require(condition, message):
    if not condition:
        raise ValueError(message)


def events(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def audit_job(job, checkpoint, artifact, partitions, regions, raw):
    seed = job["config"]["seed"]
    records, sources, weights, edges, outside, conflicts = dataset_files(ROOT / job["input_graph"], seed)
    filtered, scope = filter_scope(records, sources, weights)
    ledger = load_gzip(checkpoint / "oracle.json.gz")
    answers = {(u, v): label for u, v, label in ledger["unique_answers"]}
    require(len(answers) == len(ledger["unique_answers"]) == job["config"]["labeling_budget"] == 2000,
            "Unique oracle budget differs")
    encountered = {}
    phases = Counter()
    cached_phases = Counter()
    for phase, u, v, label, cached in ledger["calls"]:
        pair = tuple(sorted((u, v)))
        require(pair in filtered and u != v and int(records[u] == records[v]) == label
                and cached == (pair in encountered), "Oracle trace membership, label or duplicate mismatch")
        phases[phase] += 1
        cached_phases[phase] += cached
        encountered[pair] = label
    require(encountered == answers and raw["additional_refinement_oracle_queries"] == 0,
            "Oracle ledger and call trace differ")
    upstream = wdc_supervision(records, weights, answers) if job["dataset"] == "wdc" else None
    del weights

    expected_incumbent = []
    region_edges = set()
    region_nodes = set()
    for region in regions:
        groups = defaultdict(list)
        require(len({scope[u] for u in region.nodes}) == 1
                and not region_nodes.intersection(region.nodes), "Unexpected refinement region")
        region_nodes.update(region.nodes)
        for u, label in zip(region.nodes, region.incumbent):
            groups[label].append(u)
        expected_incumbent.extend(groups.values())
        region_edges.update(tuple(sorted((region.nodes[i], region.nodes[j])))
                            for i, j, _ in region.edges)
    require(region_nodes == set(records) and region_edges == {p for p in filtered if p[0] != p[1]},
            "Filtered repair scope or vertex coverage altered")
    require(expected_incumbent == partitions["graphcr"], "GraphCR incumbent differs from region inputs")
    del region_edges, filtered

    feature_rows = []
    training_rows = None
    arrays = defaultdict(Counter)
    classes = None
    for row in events(checkpoint / "graph_and_learning.jsonl.gz"):
        kind = row["kind"]
        if kind == "record_order":
            require(len(row["records"]) == len(records) and set(row["records"]) == set(records),
                    "Captured original records differ from ground truth")
        elif kind == "filtered_component":
            arrays[row["index"]]["features"] = len(row["edges"])
            feature_rows.extend((u, v) for u, v, _ in row["edges"])
        elif kind == "hard_predictions":
            arrays[row["component"]]["hard"] += len(row["predictions"])
        elif kind == "probabilities":
            arrays[row["component"]]["soft"] += len(row["probabilities"])
        elif kind == "training":
            training_rows = row
            classes = row["classes"]
    require(training_rows is not None and (checkpoint / "classifier.joblib").is_file(),
            "Trained model or training rows missing")
    reps = training_rows["representative_edge_rows"]
    for i, u, v, label in training_rows["rows"]:
        require(feature_rows[reps[i]] == (u, v) and answers[tuple(sorted((u, v)))] == label,
                "Training example does not match captured edge order and oracle")
    require(len(training_rows["rows"]) == raw["learning"]["training_rows"]
            and all(c["hard"] == c["features"] and c["soft"] ==
                    (c["features"] if 1 in classes else 0) for c in arrays.values()),
            "Training rows or prediction vector counts differ")
    del arrays, feature_rows, training_rows

    # The observer saves every bank before screening plus all candidate decisions.
    def banks(name):
        lines = events(artifact / name / "bank_and_scores.jsonl.gz")
        return (row for row in lines if row["kind"] == "bank")

    from itertools import zip_longest

    require(all(a == b for a, b in zip_longest(banks("single_model"), banks("robust"))),
            "The two refinement arms had different banks, weights or truth draws")

    true_pairs = gold_pairs(records)
    scores = {}
    for name, groups in partitions.items():
        seen = set()
        tp = fp = 0
        for group in groups:
            require(group and len(set(group)) == len(group) and not seen.intersection(group)
                    and len({scope[u] for u in group}) == 1, "Invalid saved partition")
            seen.update(group)
            for pair in combinations(sorted(group), 2):
                if pair in true_pairs:
                    tp += 1
                else:
                    fp += 1
        require(seen == set(records), "Missing or foreign records")
        scores[name] = counts_to_metrics(tp, fp, len(true_pairs) - tp)
        require(all(math.isclose(value, raw["arms"][name][metric], abs_tol=1e-14, rel_tol=0)
                    for metric, value in scores[name].items()), f"Independent pair-count mismatch for {name}")

    return {"status": "verified", "config_hash": job["config_hash"], "records": len(records),
            "gold_pairs": len(true_pairs), "input_edge_rows": edges, "input_edges_outside_records": outside,
            "conflicting_duplicate_edges": conflicts, "arms": scores,
            "oracle": {"unique": len(answers), "calls": sum(phases.values()),
                       "duplicate_calls": sum(cached_phases.values()), "calls_by_phase": dict(phases),
                       "duplicates_by_phase": dict(cached_phases), "training_rows": raw["learning"]["training_rows"],
                       "additional_refinement_queries": 0, "wdc_upstream": upstream}}


def exact_f1(score):
    return Fraction(2 * score["tp"], 2 * score["tp"] + score["fp"] + score["fn"] or 1)


def delta(row, new, old):
    return exact_f1(row["arms"][new]) - exact_f1(row["arms"][old])


COMPARISONS = (("robust", "graphcr"), ("single_model", "graphcr"), ("robust", "single_model"))


def summary(rows):
    result = {"paired_jobs": len(rows), "arms": {}, "comparisons": {}}
    for arm in ARMS:
        scores = [r["arms"][arm] for r in rows]
        means = {metric: mean(s[metric] for s in scores) for metric in ("precision", "recall", "f1")}
        result["arms"][arm] = {"macro_over_graph_jobs": means, "pooled_descriptive": counts_to_metrics(
            *(sum(s[metric] for s in scores) for metric in ("tp", "fp", "fn")))}
    for new, old in COMPARISONS:
        diffs = [delta(r, new, old) for r in rows]
        result["comparisons"][f"{new}_vs_{old}"] = {
            "mean_gain_pp": float(mean(diffs) * 100), "median_gain_pp": float(median(diffs) * 100),
            "min_gain_pp": float(min(diffs) * 100), "max_gain_pp": float(max(diffs) * 100),
            "wins": sum(x > 0 for x in diffs), "ties": sum(x == 0 for x in diffs),
            "losses": sum(x < 0 for x in diffs),
            "negative_f1": [r["id"] for r, x in zip(rows, diffs) if x < 0],
            "negative_precision": [r["id"] for r in rows if r["arms"][new]["precision"] < r["arms"][old]["precision"]],
            "negative_recall": [r["id"] for r in rows if r["arms"][new]["recall"] < r["arms"][old]["recall"]]}
    return result


def distribute(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return {group: summary(block) for group, block in sorted(out.items())}


def across_seeds(groups):
    if not set(SEEDS).issubset(groups):
        return None
    values = [groups[s] for s in SEEDS]

    def moments(x):
        return {"mean": mean(x), "sample_sd": stdev(x), "seed_values": x}

    return {"f1": {arm: moments([block["arms"][arm]["macro_over_graph_jobs"]["f1"]
                                  for block in values]) for arm in ARMS},
            "paired_gain_pp": {name: moments([block["comparisons"][name]["mean_gain_pp"]
                                               for block in values]) for name in values[0]["comparisons"]}}


def atomic_text(path, write, newline=None):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline=newline) as stream:
        write(stream)
    temporary.replace(path)


def analyze(partial=False):
    manifest = load(OUT / "manifest.json")
    rows = []
    for job in manifest["jobs"]:
        try:
            if not complete(job):
                continue
        except (FileNotFoundError, ValueError, KeyError):
            if partial:
                continue
            raise
        _, result = folders(job)
        raw = load(result / "metrics.json")
        audit = load(result / "audit.json")
        dataset = job["dataset"]
        rows.append({"id": job["id"], "dataset": dataset,
                     "corpus": "dexter" if dataset.startswith("dexter") else dataset,
                     "threshold": job["threshold"], "seed": job["config"]["seed"],
                     "arms": audit["arms"], "oracle": audit["oracle"], "learning": raw["learning"],
                     "refinement": raw["refinement"], "worker_seconds_before_audit": raw["worker_seconds_before_audit"]})
    if not partial and len(rows) != 39:
        raise RuntimeError(f"Confirmation incomplete: {len(rows)}/39")
    filename = "partial_analysis" if len(rows) != 39 else "confirmation_analysis"
    if not rows:
        save(OUT / f"{filename}.json", {"completed": 0, "planned": 39})
        return int(not partial)
    stage_seconds = defaultdict(float)
    for row in rows:
        for phase, seconds in row["learning"]["stage_seconds_excluding_capture_io"].items():
            stage_seconds[phase] += seconds
    incumbent_time = sum(stage_seconds.values())
    overhead = {}
    for arm in ARMS[1:]:
        with_capture = sum(r["refinement"][arm]["seconds_including_capture"] for r in rows)
        without_write = sum(r["refinement"][arm]["seconds_excluding_capture_write"] for r in rows)
        overhead[arm] = {"seconds_including_capture": with_capture,
                         "seconds_excluding_capture_write": without_write,
                         "overhead_percent_excluding_capture_write": 100 * without_write / incumbent_time,
                         "candidate_scores": sum(r["refinement"][arm]["capture_counts"].get(
                             "evaluated_candidates", 0) for r in rows),
                         "accepted_repairs": sum(r["refinement"][arm]["capture_counts"].get(
                             "accepted_operations", 0) for r in rows)}
    by_seed = distribute(rows, lambda r: r["seed"])
    by_graph = defaultdict(list)
    for row in rows:
        by_graph[f"{row['dataset']} {row['threshold']}"].append(row)
    dev = load(REPORT)["summary"]
    report = {"completed": len(rows), "planned": 39, "overall": summary(rows), "by_seed": by_seed,
              "across_seed_means_and_sd": None if partial else across_seeds(by_seed),
              "per_graph": {name: {"summary": summary(block),
                                  "across_seeds": across_seeds(distribute(block, lambda r: r["seed"]))}
                            for name, block in by_graph.items()},
              "by_dataset": distribute(rows, lambda r: r["dataset"]),
              "by_corpus": distribute(rows, lambda r: r["corpus"]),
              "development_seed_31_separate": dev, "runtime": {"baseline_stage_sum_seconds": dict(stage_seconds),
              "baseline_sum_seconds": incumbent_time, "refinement": overhead},
              "limitations": ["Descriptive repeated-seed evidence on existing benchmarks.",
                              "Related thresholds and repeated seeds are not independent datasets.",
                              "Pooled metrics count repeated records across thresholds and seeds.",
                              "WDC holds the reconstructed graph fixed with 1,000 upstream labels and gold-conditioned eligibility.",
                              "Timers exclude measured capture writes where possible. Instrumentation CPU work remains included."],
              "rows": rows}
    progress = OUT / "progress.json"
    if progress.exists():
        state = load(progress)
        report["runtime"]["worker_history"] = state["worker_history"]
        report["runtime"]["elapsed_wall_seconds_at_analysis_start"] = (
            state["updated_epoch"] - state["campaign_first_started_epoch"])
    save(OUT / f"{filename}.json", report)

    table = []
    for row in rows:
        table.append({**{k: row[k] for k in ("id", "dataset", "corpus", "threshold", "seed")},
                      **{f"{arm}_{key}": value for arm in ARMS for key, value in row["arms"][arm].items()},
                      **{f"{new}_vs_{old}_f1_pp": float(delta(row, new, old) * 100) for new, old in COMPARISONS},
                      "unique_oracle_labels": row["oracle"]["unique"], "oracle_calls": row["oracle"]["calls"],
                      "refinement_oracle_queries": row["oracle"]["additional_refinement_queries"]})

    def write_csv(stream):
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    atomic_text(OUT / f"{filename}.csv", write_csv, newline="")
    primary = report["overall"]["comparisons"]["robust_vs_graphcr"]
    lines = ["# Frozen GraphCR confirmation", "",
             f"Independently verified {len(rows)} of 39 paired jobs.", "",
             f"Robust mean paired F1 gain {primary['mean_gain_pp']:+.4f} percentage points. "
             f"{primary['wins']} wins, {primary['ties']} ties, {primary['losses']} losses.", "",
             "| Seed | Paired GraphCR F1 | Single F1 | Robust F1 | Robust gain (pp) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for seed, block in by_seed.items():
        means = [100 * block["arms"][arm]["macro_over_graph_jobs"]["f1"] for arm in ARMS]
        gain = block["comparisons"]["robust_vs_graphcr"]["mean_gain_pp"]
        lines.append(f"| {seed} | {means[0]:.4f}% | {means[1]:.4f}% | {means[2]:.4f}% | {gain:+.4f} |")
    lines.extend(["", "Seed 31 is development evidence and is excluded from these summaries.", "",
                  f"[Per-graph and seed metrics]({filename}.csv) · [Full analysis and audits]({filename}.json)", "",
                  *[f"- {item}" for item in report["limitations"]], ""])
    atomic_text(OUT / f"{filename}.md", lambda s: s.write("\n".join(lines)))
    return 0
