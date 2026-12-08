"""Evaluate paired independent GraphCR and frozen V1 using one training run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, process_time

# Set execution limits before importing numerical packages.
THREAD_LIMITS = {name: "1" for name in (
    "GRAPHCR_INNER_JOBS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "LOKY_MAX_CPU_COUNT",
)}
os.environ.update(THREAD_LIMITS)

if __package__:
    from .prepare import DATA, HERE, PROTOCOL, ROOT, pair_ceiling
else:
    from prepare import DATA, HERE, PROTOCOL, ROOT, pair_ceiling

RESEARCH = ROOT / "research"
VENDOR = ROOT / "vendor" / "graphCR" / "graphCR"
sys.path[:0] = [str(RESEARCH), str(ROOT), str(VENDOR.parent)]

from run_confirmation import (atomic_directory, digest, load_gzip, refine_arm,
                              save_gzip, save_index, validate_index)
from run_experiments import hash_value, load, pair_metrics, save

CONFIG = RESEARCH / "configs" / "partition_refinement.json"
RELEASE = RESEARCH / "releases" / "GraphCR-Refinement-v1.0" / "RELEASE_MANIFEST.json"
ARMS = ("graphcr", "single_model", "robust")


def frozen_evidence():
    release = load(RELEASE)
    checksums = {name: digest(RESEARCH / name)
                 for name in release["scientific_source"] if name != "vendor"}
    checksums["vendor"] = hash_value({path.relative_to(VENDOR).as_posix(): digest(path)
                                      for path in VENDOR.rglob("*.py")})
    if checksums != release["scientific_source"] or digest(CONFIG) != release["partition_refinement_config_sha256"]:
        raise ValueError("Frozen V1 code or configuration does not match release")
    return checksums


def configuration(dataset, seed, data_dir):
    from scripts.generate_manifest import FEATURES

    directory = data_dir / dataset
    prep = load(directory / "preparation.json")
    frozen_inputs = load(HERE / "input_freeze.json")[dataset]
    for key, value in prep.items():
        if key != "graph_seconds" and frozen_inputs.get(key) != value:
            raise ValueError(f"Prepared benchmark metadata differs from frozen manifest for {dataset}/{key}")
    graph = directory / "graph"
    if (set(path.name for path in graph.iterdir()) != set(prep["graph_files"])
            or {name: digest(graph / name) for name in prep["graph_files"]} != prep["graph_files"]):
        raise ValueError(f"Prepared graph checksum mismatch for {dataset}")
    if (digest(directory / "reference.json") != prep["reference_sha256"]
            or prep["protocol_sha256"] != digest(HERE / "protocol.json")
            or prep["graph_builder_sha256"] != digest(HERE / "prepare.py")):
        raise ValueError(f"Prepared benchmark reference or strategy changed for {dataset}")
    graph_features = FEATURES[PROTOCOL["feature_combination"]]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    job = {
        "id": f"{dataset}_{seed}",
        "dataset": dataset,
        "experiment": "independent_benchmark",
        "git_commit": commit,
        "config": {**load(CONFIG), "seed": seed, "labeling_budget": frozen_inputs["frozen_unique_label_cap"]},
        "input_freeze_sha256": digest(HERE / "input_freeze.json"),
        "expected_eligible_feature_rows": frozen_inputs["distinct_eligible_feature_rows"],
        "input_identity": {key: prep[key] for key in (
            "graph_files", "reference_sha256", "protocol_sha256", "graph_builder_sha256",
        )},
        "frozen_source": frozen_evidence(),
        "diagnostic_source": {str(path.relative_to(ROOT).as_posix()): digest(path)
                              for path in (Path(__file__), RESEARCH / "run_confirmation.py",
                                           RESEARCH / "confirmation_capture.py")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: version(name) for name in
                                     ("numpy", "scipy", "scikit-learn", "networkx", "joblib")},
                        **THREAD_LIMITS, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        "feature_combination": PROTOCOL["feature_combination"],
        "graph_features": graph_features["node"],
        "edge_features": graph_features["edge"],
        **{key: PROTOCOL[key] for key in ("selection_strategy", "initial_training_size",
                                         "iteration_budget", "bootstrap_classifier_count")},
        "upstream_labels": PROTOCOL["upstream_labels"],
        "oracle_type": "perfect",
        "noise_ratio": 0,
    }
    return {**job, "config_hash": hash_value(job)}, graph, prep


def load_graph(graph, seed):
    import matplotlib
    matplotlib.use("Agg")
    from graphCR.data.test_data import reader
    from graphcr_incumbent import seed_learning

    seed_learning(seed)
    entities, graphs, clusters = reader.read_data(str(graph), error_edge_ratio=0)
    if any(entity.properties for entity in entities.values()):
        raise ValueError("Independent graph passed unexpected fields to the learner")
    return entities, graphs, clusters


def filter_diagnostics(features, entities, gold):
    present = set()
    regions = []
    for graph, _ in features:
        if present.intersection(graph):
            raise ValueError("Overlapping filtered graph components")
        present.update(graph)
        regions.append(tuple(graph))
    regions.extend((record,) for record in set(entities) - present)
    return {
        "filtered_edges": sum(graph.number_of_edges() for graph, _ in features),
        "filtered_regions": len(regions),
        "maximum_filtered_region_size": max(map(len, regions)),
        "filtered_component_ceiling": pair_ceiling(regions, gold),
    }


def preflight(job, graph):
    import numpy as np
    from graphCR.active_learning.classification import generate_edge_training_data
    from graphcr_incumbent import observed_components

    entities, graphs, clusters = load_graph(graph, job["config"]["seed"])
    started = perf_counter()
    features = list(observed_components(graphs, clusters, job))
    matrix, _, _, _ = generate_edge_training_data([item[0] for item in features])
    count = len(np.unique(matrix, axis=0))
    if count != job["expected_eligible_feature_rows"]:
        raise ValueError("Eligible GraphCR feature population differs from prespecified preflight")
    diagnostics = filter_diagnostics(features, entities, load(graph.parent / "reference.json"))
    return {
        "dataset": job["dataset"], "seed": job["config"]["seed"],
        **diagnostics, "distinct_eligible_feature_rows": count,
        "feasible_unique_label_cap": min(count, job["config"]["labeling_budget"]),
        "graph_feature_seconds": perf_counter() - started,
    }


def learn(job, graph, gold, cache):
    from confirmation_capture import LearningCapture, json_lines
    from graphcr_incumbent import OracleLedger, make_regions, incumbent_partition
    from joblib import dump, load as load_joblib

    if cache.exists():
        validate_index(cache, job["config_hash"])
        return load_joblib(cache / "region_inputs.joblib"), load(cache / "learning.json")
    started = perf_counter()
    entities, graphs, clusters = load_graph(graph, job["config"]["seed"])
    if set(entities) != set(gold):
        raise ValueError("Input graph record membership differs from reference")
    load_seconds = perf_counter() - started
    oracle = OracleLedger(lambda a, b: gold[a] == gold[b], job["config"]["labeling_budget"])
    with atomic_directory(cache) as staging:
        with json_lines(staging / "graph_and_learning.jsonl.gz") as event:
            capture = LearningCapture(
                event, lambda event_name: None,
                lambda model: dump(model, staging / "classifier.joblib", compress=3),
            )
            capture.raw_graphs(entities, graphs)
            with capture.install(oracle):
                regions, learning = make_regions(entities, graphs, clusters, job, oracle)
                capture.mark("checkpoint")
        learning.update(
            stage_seconds_excluding_capture_io={
                "input": load_seconds, **{k: v for k, v in capture.times.items() if k != "checkpoint"}
            },
            elapsed_seconds_including_capture=perf_counter() - started,
            filtered_components=len(regions),
            largest_filtered_region=max(len(region.nodes) for region in regions),
            filtered_edges=sum(len(region.edges) for region in regions),
            filtered_component_ceiling=pair_ceiling((region.nodes for region in regions), gold),
        )
        save_gzip(staging / "oracle.json.gz", {
            "unique_answers": [[*pair, value] for pair, value in oracle.answers.items()],
            "calls": capture.calls,
        })
        save_gzip(staging / "incumbent.json.gz", incumbent_partition(regions))
        dump(regions, staging / "region_inputs.joblib", compress=3)
        save(staging / "learning.json", learning)
        save_index(staging, job["config_hash"])
    return regions, learning


def size_stratum(size):
    for lower, upper in ((1, 1), (2, 2), (3, 4), (5, 9), (10, 49), (50, math.inf)):
        if lower <= size <= upper:
            return f"{lower}-{upper}" if math.isfinite(upper) else f"{lower}+"


def independent_metrics(memberships, gold):
    """Independently enumerate predicted pairs and audit record coverage."""
    seen = set()
    predicted_by_size = defaultdict(Counter)
    recovered_by_size = Counter()
    true_sizes = Counter(gold.values())
    available_by_size = Counter()
    for count in true_sizes.values():
        available_by_size[size_stratum(count)] += math.comb(count, 2)

    for group in memberships:
        if not group or len(group) != len(set(group)) or seen.intersection(group):
            raise ValueError("Output contains empty or overlapping groups")
        seen.update(group)
        label = size_stratum(len(group))
        for a, b in combinations(group, 2):
            matched = gold[a] == gold[b]
            predicted_by_size[label]["tp" if matched else "fp"] += 1
            if matched:
                recovered_by_size[size_stratum(true_sizes[gold[a]])] += 1
    if seen != set(gold):
        raise ValueError("Output record IDs do not match reference record IDs")
    tp = sum(recovered_by_size.values())
    fp = sum(bucket["fp"] for bucket in predicted_by_size.values())
    fn = sum(available_by_size.values()) - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "records": len(seen),
        "predicted_clusters": len(memberships),
        "pairs_by_predicted_cluster_size": predicted_by_size,
        "recall_by_gold_entity_size": {
            label: {"tp": recovered_by_size[label], "true_pairs": available,
                    "recall": recovered_by_size[label] / available if available else None}
            for label, available in available_by_size.items()
        },
    }


def audit_oracle(ledger, gold, maximum):
    answers = {}
    for a, b, label in ledger["unique_answers"]:
        pair = tuple(sorted((a, b)))
        if a == b or pair in answers or label != int(gold[a] == gold[b]):
            raise ValueError("Invalid saved oracle answer")
        answers[pair] = label
    if len(answers) > maximum:
        raise ValueError("Oracle budget exceeded")
    calls = set()
    for phase, a, b, label, cached in ledger["calls"]:
        pair = tuple(sorted((a, b)))
        if phase not in {"initial", "active", "fallback_probe"} or label != answers[pair]:
            raise ValueError("Unexpected oracle phase or answer")
        if (pair in calls) != cached:
            raise ValueError("Oracle call ordering or cache flag mismatch")
        calls.add(pair)
    if calls != set(answers):
        raise ValueError("Oracle call coverage does not match saved answer ledger")
    return {"budget": maximum, "unique_labels": len(answers), "positive_labels": sum(answers.values()),
            "calls": len(ledger["calls"]), "refinement_calls": 0}


def peak_rss_bytes():
    if sys.platform == "win32":
        from psutil import Process
        return Process().memory_info().peak_wset
    from resource import RUSAGE_SELF, getrusage
    raw = getrusage(RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def run(job, graph, prep, out):
    started, cpu_start = perf_counter(), process_time()
    out.mkdir(parents=True, exist_ok=True)
    result = out / "result.json"
    gold = load(graph.parent / "reference.json")
    cache = out / "learning"
    if result.exists():
        previous = load(result)
        if previous["job"] != job or previous["status"] != "complete":
            raise ValueError("Saved result is from a different execution configuration")
        validate_index(cache, job["config_hash"])
        for arm in ARMS[1:]:
            validate_index(out / arm, hash_value([job["config_hash"], arm]))
        return previous
    regions, learning = learn(job, graph, gold, cache)
    ledgers = load_gzip(cache / "oracle.json.gz")
    oracle = audit_oracle(ledgers, gold, job["config"]["labeling_budget"])
    if oracle["unique_labels"] != job["config"]["labeling_budget"]:
        raise ValueError("Run did not exhaust its prespecified downstream query budget")
    arm_paths = {"graphcr": cache / "incumbent.json.gz"}
    refinement = {}
    for arm in ARMS[1:]:
        _, refinement[arm] = refine_arm(job, arm, regions, out)
        arm_paths[arm] = out / arm / "partition.json.gz"
    measures = {}
    for arm, path in arm_paths.items():
        partition = load_gzip(path)
        measures[arm] = independent_metrics(partition, gold)
        for name, value in pair_metrics(partition, gold).items():
            if not math.isclose(value, measures[arm][name], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Independent pairwise calculation disagrees for {arm}/{name}")
    report = {
        "job": job,
        "dataset": job["dataset"],
        "seed": job["config"]["seed"],
        "status": "complete",
        "measurements": measures,
        "learning": learning,
        "refinement": refinement,
        "oracle": oracle,
        "partition_sha256": {arm: digest(path) for arm, path in arm_paths.items()},
        "oracle_ledger_sha256": digest(cache / "oracle.json.gz"),
        "baseline_graph_ceiling": prep["raw_component_ceiling"],
        "wall_seconds": perf_counter() - started,
        "cpu_seconds": process_time() - cpu_start,
        "peak_rss_bytes": peak_rss_bytes(),
    }
    save(result, report)
    return report


def audit_result(run_dir, result, data_dir=DATA):
    if result["status"] != "complete":
        raise ValueError(f"Unexpected status in {run_dir}")
    job = result["job"]
    dataset, seed = result["dataset"], result["seed"]
    payload = {k: value for k, value in job.items() if k != "config_hash"}
    if (job["config_hash"] != hash_value(payload) or job["id"] != f"{dataset}_{seed}"
            or job["dataset"] != dataset or job["config"]["seed"] != seed):
        raise ValueError(f"Experiment identity audit failed in {run_dir}")
    frozen = load(HERE / "input_freeze.json")[dataset]
    data_folder = data_dir / dataset
    prep = load(data_folder / "preparation.json")
    for field, expected in job["input_identity"].items():
        if expected != prep[field] or expected != frozen[field]:
            raise ValueError(f"Input identity mismatch for {field}")
    ref = data_folder / "reference.json"
    if digest(ref) != job["input_identity"]["reference_sha256"]:
        raise ValueError(f"Reference identity mismatch in {run_dir}")
    for name, expected in job["input_identity"]["graph_files"].items():
        if digest(data_folder / "graph" / name) != expected:
            raise ValueError(f"Input graph bytes changed for {dataset}")
    gold = load(ref)
    learning = run_dir / "learning"
    validate_index(learning, job["config_hash"])
    oracle_file = learning / "oracle.json.gz"
    if digest(oracle_file) != result["oracle_ledger_sha256"]:
        raise ValueError(f"Oracle digest mismatch in {run_dir}")
    oracle = audit_oracle(load_gzip(oracle_file), gold, frozen["frozen_unique_label_cap"])
    if oracle != result["oracle"] or oracle["unique_labels"] != oracle["budget"]:
        raise ValueError(f"Oracle count audit disagrees in {run_dir}")

    partitions = {"graphcr": learning / "incumbent.json.gz"}
    for arm in ARMS[1:]:
        validate_index(run_dir / arm, hash_value([job["config_hash"], arm]))
        partitions[arm] = run_dir / arm / "partition.json.gz"
    baseline = None
    for arm, path in partitions.items():
        if digest(path) != result["partition_sha256"][arm]:
            raise ValueError(f"Partition bytes changed for {dataset}/{seed}/{arm}")
        scores = independent_metrics(load_gzip(path), gold)
        if any(not math.isclose(value, result["measurements"][arm][key], abs_tol=1e-12)
               for key, value in scores.items() if isinstance(value, (int, float))):
            raise ValueError(f"Post-run metric audit disagrees for {dataset}/{seed}/{arm}")
        if arm == "graphcr":
            baseline = scores
        yield arm, scores, baseline, oracle["unique_labels"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(PROTOCOL["datasets"]), required=True)
    parser.add_argument("--seed", required=True, choices=PROTOCOL["seeds"], type=int)
    parser.add_argument("--data-dir", default=DATA, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Count GraphCR-eligible rows without any oracle queries")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 before starting this runner.")
    if not args.preflight and args.out is None:
        parser.error("Set --out for a full job or use --preflight.")
    job, graph, prep = configuration(args.dataset, args.seed, args.data_dir)
    if args.preflight:
        import json
        print(json.dumps(preflight(job, graph)), flush=True)
        return
    report = run(job, graph, prep, args.out.resolve())
    print(f"{job['id']} independently scored with {report['oracle']['unique_labels']} labels.", flush=True)


if __name__ == "__main__":
    main()
