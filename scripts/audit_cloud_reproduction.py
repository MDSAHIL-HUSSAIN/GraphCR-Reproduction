"""Independently check synchronized reproduction shards and replicate Figure 7 means."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from audit_experiment_scope import canonical_hash
from generate_manifest import checksum

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DATASETS = {"DS-C0": "dexter_c0", "DS-C50": "dexter_c50", "DS-C100": "dexter_c100", "DS2-MusicBrainz": "musicbrainz", "DS-WDC": "wdc"}
FIELDS = (
    "dataset", "threshold", "seed", "labeling_budget", "iteration_budget", "oracle_type",
    "feature_combination", "graph_features", "edge_features", "selection_strategy", "noise_ratio",
    "input_graph_checksum", "baseline_method",
)


def read_json(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    root = args.snapshot
    manifest = {row["experiment_id"]: row for row in yaml.safe_load(
        (root / "configs/experiment_manifest_audited.yaml").read_bytes())["experiments"]}
    source = yaml.safe_load((root / "configs/experiment_manifest.yaml").read_bytes())["experiments"]
    if {row["experiment_id"] for row in source} != {
        key for row in manifest.values() for key in row["source_experiment_ids"]
    }:
        raise ValueError("Original and canonical manifests differ on logical row IDs")
    records = {}
    issues = []
    counts = Counter()
    for location in ("local", "cloud"):
        for path in sorted((root / "results" / location / "shards").glob("*.json")):
            row = read_json(path)
            key = path.stem
            if row["execution_status"] != "completed":
                counts[(location, row["execution_status"])] += 1
                continue
            expected = manifest.get(key)
            if expected is None or key in records or row.get("experiment_id") != key:
                issues.append([key, "unknown, duplicate, or mismatched shard identity"])
                continue
            records[key] = row
            counts[(location, row["baseline_method"])] += 1
            if row.get("canonical_hash") != expected["canonical_hash"] or any(
                row.get(field) != expected.get(field) for field in FIELDS
            ):
                issues.append([key, "configuration mismatch"])
    for key, row in manifest.items():
        if canonical_hash(row, row["implementation_hash"]) != row["canonical_hash"]:
            issues.append([key, "canonical hash does not recompute"])
    graph_checks = {
        row["input_graph"]: row["input_graph_checksum"]
        for row in manifest.values() if row.get("input_graph")
    }
    for path, expected in graph_checks.items():
        if checksum(ROOT / path) != expected:
            issues.append([path, "local graph checksum mismatch"])
    raw = {}
    for path in (root / "results/raw").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("execution_status") == "completed":
                    raw[row["experiment_id"]] = row
    for key, row in manifest.items():
        if row["status"] != "completed":
            continue
        imports = [raw[source_key].copy() for source_key in row["completed_source_experiment_ids"] if source_key in raw]
        for item in imports:
            item["dataset"] = KAGGLE_DATASETS.get(item["dataset"], item["dataset"])
        if len(imports) != 1 or any(imports[0].get(f) != row.get(f) for f in FIELDS if f != "baseline_method"):
            issues.append([key, "Kaggle source/configuration mismatch"])
            continue
        records[key] = {**imports[0], **row, "execution_status": "completed"}
    verified_metrics = 0
    precision_recall_only = 0
    for key, row in records.items():
        if not all(row.get(k) is not None for k in ("precision", "recall", "f1")):
            continue
        tp, fp, fn = (row.get(k) for k in ("tp", "fp", "fn"))
        if all(v is not None for v in (tp, fp, fn)):
            expected = (tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0,
                        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
            verified_metrics += 1
        else:
            p, r = row["precision"], row["recall"]
            expected = (p, r, 2 * p * r / (p + r) if p + r else 0)
            precision_recall_only += 1
        if any(not math.isclose(row[k], value, abs_tol=1e-8) for k, value in zip(
            ("precision", "recall", "f1"), expected
        )):
            issues.append([key, "metric arithmetic mismatch"])
    grouped = defaultdict(list)
    for row in records.values():
        for target in row["paper_targets"]:
            key = (target["group"], row["dataset"], row["threshold"], row["baseline_method"],
                   row["feature_combination"], row["selection_strategy"], row["labeling_budget"], row["noise_ratio"])
            grouped[key].append(row)
    aggregated = []
    for key, group in sorted(grouped.items(), key=lambda item: str(item[0])):
        rows = [row["f1"] for row in group if row.get("f1") is not None]
        aggregated.append(dict(zip(
            ("group", "dataset", "threshold", "method", "features", "strategy", "budget", "noise"), key
        ), repetitions=len(group), seeds=sorted({row["seed"] for row in group if row["seed"] is not None}),
            f1_mean=statistics.mean(rows) if rows else None, f1_std=statistics.stdev(rows) if len(rows) > 1 else None))
    figure = []
    for bar in read_json(ROOT / "research/reports/GRAPHCR_FIGURE7_DIGITIZATION.json")["bars"]:
        groups = [
            row for row in aggregated if row["group"] == "E05" and row["dataset"] == bar["dataset"]
            and row["threshold"] == bar["threshold"] and row["method"] == "graphcr" and row["budget"] == 2000
        ]
        for row in groups:
            figure.append({**row, "published_f1": bar["f1"], "digitization_tolerance": bar["digitization_tolerance"],
                           "delta_pp": 100 * (row["f1_mean"] - bar["f1"])})
    postprocess = root / "results/comparisons/e06_status.json"
    e06 = read_json(postprocess) if postprocess.exists() else None
    out = root.parent
    report = {
        "logical_rows": len(source), "canonical_rows": len(manifest), "duplicates": len(source) - len(manifest),
        "canonical_completed_shards": sum(count for (location, kind), count in counts.items()
                                         if kind not in {"failed", "running"}),
        "shard_breakdown": {f"{location}:{kind}": count for (location, kind), count in sorted(counts.items())},
        "kaggle_imports": sum(row["status"] == "completed" for row in manifest.values()),
        "blocked": dict(Counter(row["baseline_method"] for row in manifest.values()
                                if row["status"].startswith("blocked"))),
        "outstanding": [{"id": key, "method": row["baseline_method"]} for key, row in manifest.items()
                        if key not in records and row["status"] == "pending"
                        and not (e06 and row["baseline_method"] == "bayesian_signed_rank")],
        "e06": e06,
        "input_graph_checksums": graph_checks, "metric_arithmetic_checked": verified_metrics,
        "harmonic_mean_only_checked": precision_recall_only, "issues": issues,
        "manifest_sha256": hashlib.sha256((root / "configs/experiment_manifest_audited.yaml").read_bytes()).hexdigest(),
        "figure7": figure,
    }
    (out / "reproduction_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, rows in (("paper_results_with_imports", aggregated), ("figure7_comparison", figure)):
        (out / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({k: v for k, v in report.items() if k not in {"figure7", "input_graph_checksums"}}, indent=2))


if __name__ == "__main__":
    main()


