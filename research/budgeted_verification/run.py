"""Run or audit a matched, budget-reallocated GraphCR + V1 experiment."""
import argparse
from collections import Counter
from importlib.metadata import version
from math import comb
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from verification import Components, discover, index_partition, verify

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
sys.path[:0] = [str(RESEARCH / "active_acquisition"), str(RESEARCH)]
for thread_variable in ("GRAPHCR_INNER_JOBS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"
from cloud_worker import baseline, feature_components, graph_directory, graph_input_hash, independent_metrics
from confirmation_capture import LearningCapture
from run_confirmation import atomic_directory, digest, load_gzip, save_gzip, save_index, validate_index
from run_experiments import hash_value, load, pair_metrics, save
from run_partition_refinement import plan
from shard_order import read_ordered
from experiment import output_lock

REFS = RESEARCH / "active_acquisition" / "cloud_reference"
RELEASE = RESEARCH / "releases" / "GraphCR-Refinement-v1.0" / "RELEASE_MANIFEST.json"
REF_FREEZE = RESEARCH / "classifier_replacement" / "bundle" / "freeze.json"


def registered(path, release):
    expected = release["files"][path.relative_to(ROOT).as_posix()]["sha256"]
    if digest(path) != expected:
        raise ValueError(f"Frozen V1 artifact differs: {path}")
    return path


def frozen_partition(name, release):
    source = release["jobs"][name]
    if source["kind"] == "development":
        path = registered(ROOT / source["partitions_ledger_and_decisions"], release)
        return load(path)["partitions"]["robust"], digest(path)
    path = registered(ROOT / source["result"] / "robust" / "partition.json.gz", release)
    return load_gzip(path), digest(path)


def component_index(records, components):
    owner = {}
    for i, nodes in enumerate(components):
        for u in nodes:
            if u in owner:
                raise ValueError("Overlapping graph components")
            owner[u] = i
    for i, u in enumerate(sorted(set(records) - owner.keys()), start=len(components)):
        owner[u] = i
    if owner.keys() != records.keys():
        raise ValueError("Graph has records outside the input population")
    return owner


def checked_metrics(partition, gold):
    metrics = independent_metrics(partition, gold)
    if metrics != pair_metrics(partition, gold):
        raise ValueError("Independent partition metrics disagree")
    return metrics


def coverage(partition, bank, gold, filtered, raw):
    """Post-hoc ceilings using truth only after the static bank is built."""
    owner = index_partition(partition, gold)
    connected = Components(range(len(partition)))
    for _, u, v in bank:
        connected.join(owner[u], owner[v])
    candidate_blocks = {u: connected.find(i) for u, i in owner.items()}

    def true_pairs(scope):
        return sum(comb(n, 2) for n in Counter((gold[u], x) for u, x in scope.items()).values())

    counts = Counter((owner[u], gold[u]) for u in gold)
    direct = {}
    for (i, entity), n in counts.items():
        direct.setdefault(i, {})[entity] = n
    mass = 0
    for _, u, v in bank:
        a, b = direct[owner[u]], direct[owner[v]]
        if len(a) > len(b):
            a, b = b, a
        mass += sum(n * b.get(e, 0) for e, n in a.items())
    filtered_tp, raw_tp = true_pairs(filtered), true_pairs(raw)
    incumbent_tp, linked_tp = true_pairs(owner), true_pairs(candidate_blocks)
    total = sum(comb(n, 2) for n in Counter(gold.values()).values())
    return dict(candidate_fragment_pairs=len(bank), direct_candidate_true_pair_mass=mass,
                candidate_connected_additional_true_pair_ceiling=linked_tp-incumbent_tp,
                missed_within_filtered=filtered_tp-incumbent_tp, missed_across_filtered_within_raw=raw_tp-filtered_tp,
                missed_across_raw=total-raw_tp, raw_component_recall_ceiling=raw_tp/total if total else 0.)


def learn(directory, key, entities, graphs, clusters, components, job, protocol, ask):
    import graphcr_incumbent as incumbent
    from joblib import dump
    import partition_refinement as refinement

    oracle = incumbent.OracleLedger(ask, protocol["learning_labels"])
    options = {k:job["config"][k] for k in ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain")}
    options["models"] = tuple(refinement.EvidenceModel(**m) for m in job["config"]["models"])
    events = []
    with atomic_directory(directory) as stage:
        def capture_training(event):
            if event["kind"] == "training":
                events.append({k: v for k, v in event.items() if k != "representative_edge_rows"})

        capture = LearningCapture(capture_training, lambda phase: print(phase, flush=True),
                                  lambda model: dump(model, stage / "classifier.joblib", compress=3))
        with capture.install(oracle), patch.object(incumbent, "observed_components", return_value=iter(components)):
            regions, properties = incumbent.make_regions(entities, graphs, clusters, job, oracle)
        capture.mark("refinement")
        if len(oracle.answers) != protocol["learning_labels"]:
            raise ValueError("Original acquisition failed to spend the registered 1,800-label budget")
        refined, decisions = refinement.refine(regions, job["config"]["seed"], criterion="robust", **options)
        capture.mark("checkpoint")
        save_gzip(stage / "graphcr.json.gz", incumbent.incumbent_partition(regions))
        save_gzip(stage / "v1.json.gz", refined)
        save_gzip(stage / "decisions.json.gz", decisions)
        save_gzip(stage / "training.json.gz", dict(rows=events, calls=capture.calls,
                  answers=[[*p, y] for p, y in oracle.answers.items()]))
        save(stage / "timings.json", {**properties, "seconds": {k: v for k, v in capture.times.items()
             if k != "checkpoint"}})
        save_index(stage, key)


def audit_verification(partition, final, bank, train, acquired, trace, protocol, gold):
    answers = {(u, v): y for u, v, y in acquired}
    if (len(answers) != len(acquired) or train.keys() & answers.keys()
            or len(train) != protocol["learning_labels"] or len(answers) > protocol["verification_labels"]):
        raise ValueError("Oracle budget or uniqueness audit failed")
    if any(y != int(gold[u] == gold[v]) for ledger in (train, answers) for (u, v), y in ledger.items()):
        raise ValueError("Saved oracle answer differs from benchmark truth")
    expected, expected_queries, expected_trace = verify(
        partition, bank, train, lambda u, v: answers[u, v], protocol["verification_labels"],
        protocol["max_queries_per_join"])
    if (hash_value(expected) != hash_value(final) or expected_queries != acquired or expected_trace != trace):
        raise ValueError("Saved join decisions do not replay from the recorded oracle answers")
    before, after = checked_metrics(partition, gold), checked_metrics(final, gold)
    if before["fp"] != after["fp"] or after["tp"]-before["tp"] != sum(
            event["exposure"] for event in trace if event["outcome"] == "accepted"):
        raise ValueError("A verified join implied an unproved or false pair")
    return before, after


def run(name, out, mode):
    import graphcr_incumbent as incumbent
    from graphCR.data.test_data import famer_constant, reader
    from graphCR.feature_generation import graph_construction

    manifest = load(REFS / "manifest.json")
    if (digest(REFS / "manifest.json") != load(REF_FREEZE)["reference_manifest_sha256"]
            or digest(REFS / "input_order.json") != manifest["input_order_sha256"]
            or digest(RELEASE) != manifest["release_sha256"]):
        raise ValueError("Frozen baseline manifest, input order or release receipt differs")
    ref, release = baseline(REFS, manifest, name), load(RELEASE)
    job, protocol = ref["job"], load(HERE / "protocol.json")
    current = {row["id"]: row for row in plan()}[name.rsplit("_", 1)[0] + "_31"]
    if (job["code"] != current["code"] or job["code"] != release["scientific_source"]
            or ref["baseline_config_hash"] is None
            or release["benchmark_graphs"][job["input_graph"]] != job["input_graph_checksum"]
            or job["config"]["labeling_budget"] != protocol["baseline_labels"]
            or protocol["learning_labels"] + protocol["verification_labels"] != protocol["baseline_labels"]):
        raise ValueError("Frozen source, graph or label budget mismatch")
    for package in ("numpy", "networkx", "scipy", "scikit-learn"):
        if version(package) != job["software"][package]:
            raise ValueError(f"Incompatible scientific dependency: {package}")
    start = perf_counter()
    root = graph_directory(job, REFS)
    if graph_input_hash(root) != job["input_graph_checksum"]:
        raise ValueError("Input graph checksum mismatch")
    incumbent.seed_learning(job["config"]["seed"])
    entities, graphs, clusters = read_ordered(reader, job, root, REFS)
    raw = component_index(entities, graphs)
    baseline_groups, partition_hash = frozen_partition(name, release)
    key = hash_value(dict(job=job, reference=digest(REFS / name / "baseline.json"), protocol=protocol,
                         baseline_partition=partition_hash,
                         input_order=manifest["input_order_sha256"],
                         source={path: digest(HERE / path) for path in ("run.py", "verification.py")}))
    folder = out / name
    with output_lock(folder / "worker.lock"):
        result_dir, checkpoint = folder / "final", folder / "learning"
        if mode == "run" and result_dir.exists():
            validate_index(checkpoint, key)
            validate_index(result_dir, key)
            return load(result_dir / "result.json")
        if mode == "coverage" or mode == "audit" or checkpoint.exists():
            components = None
            filtered_graphs = [g for graph, cluster in zip(graphs, clusters)
                               for g in graph_construction.filter_links(cluster, graph)[1] if len(g) >= 2]
        else:
            components = feature_components(job, graphs, clusters, REFS / name / "filtered.jsonl.gz",
                                            ref["cached_features_sha256"])
            filtered_graphs = [g for g, _ in components]
        filtered = component_index(entities, filtered_graphs)
        del filtered_graphs

        def ask(u, v):
            return int(entities[u].properties[famer_constant.REC_ID] ==
                       entities[v].properties[famer_constant.REC_ID])

        if mode == "coverage":
            bank = discover(graphs, filtered, baseline_groups)
            gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
            result = coverage(baseline_groups, bank, gold, filtered, raw)
            if checked_metrics(baseline_groups, gold) != ref["arms"]["robust"]:
                raise ValueError("Frozen V1 metrics differ")
            save(folder / "coverage.json", dict(id=name, identity=key, **result))
            return result
        prep_seconds = perf_counter()-start
        if mode == "run" and not checkpoint.exists():
            learn(checkpoint, key, entities, graphs, clusters, components, job, protocol, ask)
        validate_index(checkpoint, key)
        partition = load_gzip(checkpoint / "v1.json.gz")
        train = {(u, v): y for u, v, y in load_gzip(checkpoint / "training.json.gz")["answers"]}
        started = perf_counter()
        bank = discover(graphs, filtered, partition)
        if mode == "audit":
            validate_index(result_dir, key)
            if hash_value(bank) != hash_value(load_gzip(result_dir / "candidates.json.gz")):
                raise ValueError("Saved candidate bank differs from frozen discovery")
            final = load_gzip(result_dir / "partition.json.gz")
            acquired = load_gzip(result_dir / "verification_ledger.json.gz")
            trace = load_gzip(result_dir / "verification_trace.json.gz")
        else:
            final, acquired, trace = verify(partition, bank, train, ask, protocol["verification_labels"],
                                            protocol["max_queries_per_join"])
        verification_seconds = perf_counter()-started
        # From here on, benchmark truth is available for post-hoc evaluation only.
        gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
        before, after = audit_verification(partition, final, bank, train, acquired, trace, protocol, gold)
        full = checked_metrics(baseline_groups, gold)
        if full != ref["arms"]["robust"]:
            raise ValueError("Frozen V1 metrics differ")
        metrics = dict(rf_v1_2000=full, rf_v1_1800=before, rf_v1_1800_verified=after,
                       rf_1800=checked_metrics(load_gzip(checkpoint / "graphcr.json.gz"), gold))
        if mode == "audit":
            saved = load(result_dir / "result.json")
            if metrics != saved["metrics"]:
                raise ValueError("Saved metrics differ from independently evaluated partitions")
            return saved
        result = dict(id=name, seed=job["config"]["seed"], dataset=job["dataset"], threshold=job["threshold"],
                      identity=key, protocol=protocol, input_sha256=job["input_graph_checksum"], metrics=metrics,
                      preparation_seconds=prep_seconds, verification_seconds=verification_seconds,
                      learning=load(checkpoint / "timings.json"), oracle_answers=len(train)+len(acquired),
                      verification_answers=len(acquired), coverage=coverage(partition, bank, gold, filtered, raw),
                      outcomes=Counter(event["outcome"] for event in trace),
                      largest_accepted_exposure=max((e["exposure"] for e in trace if e["outcome"] == "accepted"),
                                                    default=0))
        with atomic_directory(result_dir) as stage:
            save_gzip(stage / "candidates.json.gz", bank)
            save_gzip(stage / "partition.json.gz", final)
            save_gzip(stage / "verification_ledger.json.gz", acquired)
            save_gzip(stage / "verification_trace.json.gz", trace)
            save(stage / "result.json", result)
            save_index(stage, key)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "coverage", "run", "audit"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--seed", type=int, choices=(31, 41, 59, 71), default=31)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    jobs = [job["id"] for job in load(REFS / "manifest.json")["jobs"] if job["seed"] == args.seed]
    if args.mode == "list":
        print(*jobs, sep="\n")
    else:
        if args.job and args.job not in jobs:
            parser.error("Choose a full graph ID from the selected seed")
        for name in ([args.job] if args.job else jobs):
            result = run(name, args.out, args.mode)
            print(name, result.get("metrics", result), flush=True)
