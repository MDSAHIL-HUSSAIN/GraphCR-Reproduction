"""Train CPAL once per frozen job, checkpoint the model, and run robust V1."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
from importlib.metadata import version
from itertools import zip_longest
import json
from math import comb
import os
from pathlib import Path
from time import perf_counter

from experiment import HERE, ROOT, load, output_lock, save, use_acquisition
from shard_order import read_ordered
from run_confirmation import atomic_directory, digest, load_gzip, save_gzip, save_index, validate_index

import numpy as np
import psutil


def baseline(root, manifest, name):
    entry = next(item for item in manifest["jobs"] if item["id"] == name)
    source = root/name/"baseline.json"
    if digest(source) != entry["baseline_sha256"]:
        raise ValueError("Baseline bundle checksum mismatch")
    return load(source)


def graph_input_hash(folder):
    if not folder.is_dir():
        return None
    sha = sha256()
    paths = sorted((p for p in folder.rglob("*") if p.is_file()),
                   key=lambda p: p.relative_to(folder).as_posix().casefold())
    for path in paths:
        sha.update(path.relative_to(folder).as_posix().encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                sha.update(chunk)
    return sha.hexdigest()


def graph_directory(job, reference_root):
    # Prefer the isolated, verified copy when supplied so the existing guest
    # reproduction graph is left intact.
    bundled = reference_root/"graphs"/job["input_graph_checksum"]
    return bundled if bundled.is_dir() else ROOT/job["input_graph"]


def feature_components(job, graphs, clusters, path, sha):
    import graphcr_incumbent as incumbent
    from graphCR.feature_generation import graph_construction
    from graphCR.feature_generation.constant import FEATURE_VECTOR

    if sha is None:
        return list(incumbent.observed_components(graphs, clusters, job))
    if digest(path) != sha:
        raise ValueError("Frozen feature cache checksum mismatch")

    def filtered():
        for graph, cluster in zip(graphs, clusters):
            parts, subgraphs = graph_construction.filter_links(cluster, graph)
            yield from ((g, c) for g, c in zip(subgraphs, parts) if len(g) >= 2)

    result = []
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for row, component in zip_longest(source, filtered()):
            if row is None or component is None:
                raise ValueError("Frozen feature cache component count mismatch")
            graph, cluster = component
            row = json.loads(row)
            if ([u for u, _ in row["nodes"]] != list(graph)
                    or [(u, v) for u, v, _ in row["edges"]] != list(graph.edges())):
                raise ValueError("Frozen feature cache node or edge order differs")
            for u, vector in row["nodes"]:
                graph.nodes[u][FEATURE_VECTOR] = np.asarray(vector) if vector is not None else None
            for u, v, vector in row["edges"]:
                graph[u][v][FEATURE_VECTOR] = np.asarray(vector)
            result.append((graph, cluster))
    return result


def independent_metrics(groups, gold):
    seen = set()
    hits = predicted = 0
    for group in groups:
        if not group or len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("Partition contains an empty cluster or duplicate record")
        seen.update(group)
        predicted += comb(len(group), 2)
        hits += sum(comb(n, 2) for n in Counter(gold[u] for u in group).values())
    if seen != gold.keys():
        raise ValueError("Final partition has incomplete record coverage")
    actual = sum(comb(n, 2) for n in Counter(gold.values()).values())
    return dict(tp=hits, fp=predicted-hits, fn=actual-hits,
                precision=hits/predicted if predicted else 0.,
                recall=hits/actual if actual else 0.,
                f1=2*hits/(predicted+actual) if predicted+actual else 0.)


def result(out, ref):
    job = ref["job"]
    directory = out/job["id"]/"final"
    if not directory.exists():
        return None
    validate_index(directory, job["config_hash"])
    validate_index(directory.parent/"learning", job["config_hash"])
    return load(directory/"result.json")


def acquire(job, ref, reference_root, directory, entities, graphs, clusters, gold):
    from confirmation_capture import LearningCapture, json_lines
    import graphcr_incumbent as incumbent
    from joblib import dump
    from selector import PartitionAwareSelector

    started = perf_counter()
    components = feature_components(job, graphs, clusters, reference_root/job["id"]/"filtered.jsonl.gz",
                                    ref["cached_features_sha256"])
    features_seconds = perf_counter()-started
    selector = PartitionAwareSelector(components, job["acquisition_experiment"]["shortlist_multiplier"])
    oracle = incumbent.OracleLedger(lambda u, v: gold[u] == gold[v], 2000)
    warm = []

    def validate_warm(initial):
        if (not initial or ref["ledger"][:len(initial)] != initial
                or (ref["warm"] is not None and ref["warm"] != initial)):
            raise ValueError("CPAL warm-start ledger differs from the frozen baseline")
        print(f"warm_start_verified: {len(initial)} unique answers, matched frozen baseline", flush=True)

    with atomic_directory(directory) as stage, ExitStack() as stack:
        event = stack.enter_context(json_lines(stage/"training.jsonl.gz"))
        capture = LearningCapture(
            lambda row: event(row) if row["kind"] == "training" else None,
            lambda phase: print(phase, flush=True),
            lambda model: dump(model, stage/"classifier.joblib", compress=3))
        stack.enter_context(capture.install(oracle))
        stack.enter_context(use_acquisition(incumbent, components, "partition_aware", selector, oracle, warm, validate_warm))
        regions, properties = incumbent.make_regions(entities, graphs, clusters, job, oracle)
        capture.mark("checkpoint")
        labels = [[*pair, y] for pair, y in oracle.answers.items()]
        if len(labels) != 2000:
            raise ValueError(f"Expected exactly 2,000 unique oracle answers, received {len(labels)}")
        validate_warm(warm)
        save_gzip(stage/"oracle.json.gz", {"unique_answers":labels, "calls":capture.calls, "warm_start":warm})
        save_gzip(stage/"query_trace.json.gz", selector.rounds)
        save_gzip(stage/"incumbent.json.gz", incumbent.incumbent_partition(regions))
        dump(regions, stage/"region_inputs.joblib", compress=3)
        save(stage/"learning.json", dict(**properties, feature_seconds=features_seconds,
             feature_cache_reused=ref["cached_features_sha256"] is not None,
             stage_seconds={k:v for k,v in capture.times.items() if k != "checkpoint"},
             counterfactual_seconds=sum(r["counterfactual_seconds"] for r in selector.rounds),
             counterfactual_cache_hits=sum(r["cached_counterfactuals"] for r in selector.rounds),
             counterfactual_computations=sum(r["simulated_edges"] for r in selector.rounds),
             labels=2000, wall_seconds=perf_counter()-started))
        # Close the compressed stream before hashing its contents.
        stack.close()
        save_index(stage, job["config_hash"])
    return regions


def run_job(reference_root, manifest, name, out):
    import matplotlib
    matplotlib.use("Agg")
    from graphCR.data.test_data import famer_constant, reader
    import graphcr_incumbent as incumbent
    from joblib import load as load_model
    import partition_refinement as refinement

    ref = baseline(reference_root, manifest, name)
    job = ref["job"]
    folder = out/name
    with output_lock(folder/"worker.lock"):
        completed = result(out, ref)
        if completed is not None:
            return completed
        for package in ("numpy", "networkx", "scipy", "scikit-learn"):
            if version(package) != job["software"][package]:
                raise ValueError(f"Incompatible scientific dependency {package}")
        root = graph_directory(job, reference_root)
        if graph_input_hash(root) != job["input_graph_checksum"]:
            raise ValueError("Benchmark input graph checksum differs")
        incumbent.seed_learning(job["config"]["seed"])
        if digest(reference_root/"input_order.json") != manifest["input_order_sha256"]:
            raise ValueError("Frozen input shard-order checksum differs")
        entities, graphs, clusters = read_ordered(reader, job, root, reference_root)
        gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
        checkpoint = folder/"learning"
        if checkpoint.exists():
            validate_index(checkpoint, job["config_hash"])
            regions = load_model(checkpoint/"region_inputs.joblib")
        else:
            regions = acquire(job, ref, reference_root, checkpoint, entities, graphs, clusters, gold)
        del entities, graphs, clusters
        cfg = job["config"]
        options = {k:cfg[k] for k in ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain")}
        options["models"] = tuple(refinement.EvidenceModel(**model) for model in cfg["models"])
        started = perf_counter()
        refined, decisions = refinement.refine(regions, cfg["seed"], criterion="robust", **options)
        refinement_seconds = perf_counter()-started
        metrics = {"graphcr_cpal":independent_metrics(load_gzip(checkpoint/"incumbent.json.gz"), gold),
                   "graphcr_cpal_v1":independent_metrics(refined, gold)}
        from run_experiments import pair_metrics
        if metrics["graphcr_cpal_v1"] != pair_metrics(refined, gold):
            raise ValueError("Independent final audit disagrees")
        for row in metrics.values():
            if row["tp"] + row["fn"] != ref["arms"]["robust"]["tp"] + ref["arms"]["robust"]["fn"]:
                raise ValueError("Frozen baseline ground-truth denominator differs")
        mem = psutil.Process().memory_info()
        if hasattr(mem, "peak_wset"):
            peak = mem.peak_wset
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        data = dict(id=name, dataset=job["dataset"], threshold=job["threshold"], seed=cfg["seed"],
                    input_graph_checksum=job["input_graph_checksum"], config_hash=job["config_hash"],
                    original=ref["arms"], metrics=metrics, learning=load(checkpoint/"learning.json"),
                    refinement_seconds=refinement_seconds, peak_memory_bytes=peak, records=len(gold),
                    oracle_labels=2000, refinement_oracle_queries=0, warm_start_verified=True)
        with atomic_directory(folder/"final") as stage:
            save_gzip(stage/"partition.json.gz", refined)
            save_gzip(stage/"refinement_decisions.json.gz", decisions)
            save(stage/"result.json", data)
            save_index(stage, job["config_hash"])
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("job")
    args = parser.parse_args()
    manifest = load(args.references/"manifest.json")
    for source, sha in manifest["sources"].items():
        if digest(HERE/source) != sha:
            raise SystemExit(f"Frozen CPAL source differs: {source}")
    result = run_job(args.references, manifest, args.job, args.out)
    print(result["id"], result["metrics"], flush=True)

