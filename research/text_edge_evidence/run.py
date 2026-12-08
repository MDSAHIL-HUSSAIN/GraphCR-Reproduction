"""Run matched RF, character TF-IDF + RF, and MiniLM + RF through frozen V1."""
import argparse
import ast
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
REPLACEMENT = RESEARCH / "classifier_replacement"
REFS = RESEARCH / "active_acquisition" / "cloud_reference"
RELEASE = RESEARCH / "releases" / "GraphCR-Refinement-v1.0" / "RELEASE_MANIFEST.json"
ARMS = ("graph_only", "character_tfidf", "minilm")
for variable in ("GRAPHCR_INNER_JOBS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path[:0] = [str(REPLACEMENT), str(RESEARCH / "active_acquisition"), str(RESEARCH)]

from cloud_worker import baseline, feature_components, graph_directory, graph_input_hash, independent_metrics
from experiment import load, output_lock, save
from features import documents, edge_cosine, lexical_vectors
from joblib import dump
from models import BinaryModel, GraphPredictions
import numpy as np
from run_confirmation import atomic_directory, digest, load_gzip, save_gzip, save_index, validate_index
from run_experiments import hash_value, pair_metrics
from run_partition_refinement import plan
from shard_order import read_ordered
from sklearn.ensemble import RandomForestClassifier
from worker import frozen_inputs

PROTOCOL = load(HERE / "protocol.json")


def forest_parameters(name, captured, release, seed):
    if captured["training"] is not None:
        params = captured["training"]["params"]
        provenance = "frozen final training receipt"
    else:
        marker = "Best Hyperparameters: "
        for folder in ("logs", "parallel_stage/logs"):
            relative = f"research/refinement_runs/{folder}/{name}.log"
            path = ROOT / relative
            if relative not in release["files"] or digest(path) != release["files"][relative]["sha256"]:
                continue
            rows = [line[len(marker):] for line in path.read_text(encoding="utf-8-sig").splitlines()
                    if line.startswith(marker)]
            if len(rows) == 1:
                params = ast.literal_eval(rows[0])
                provenance = relative
                break
        else:
            raise ValueError(f"Cannot verify original Random Forest hyperparameters for {name}")
    return {**params, "random_state": seed, "n_jobs": 1}, provenance


def fit_rows(name, ref, captured, freeze):
    expected = captured["properties"]["training_rows"]
    authorized = {tuple(sorted((u, v))): y for u, v, y in ref["ledger"]}
    if len(authorized) != 2000 or len(ref["ledger"]) != 2000:
        raise ValueError("Expected the original 2,000 unique acquired labels")
    if captured["training"] is not None:
        rows = [(tuple(sorted((u, v))), y) for _, u, v, y in captured["training"]["rows"]]
        provenance = "frozen final training receipt"
    else:
        archive = REPLACEMENT/"cloud_retrieved"/"cloud_runs"/name
        copies = []
        for arm in ("catboost", "lightgbm", "extra_trees"):
            directory = archive/arm
            validate_index(directory, freeze)
            result = load(directory/"result.json")
            if result["reference_sha256"] != digest(REFS/name/"baseline.json"):
                raise ValueError("Archived replacement fit rows refer to a different baseline")
            copies.append(load_gzip(directory/"training.json.gz"))
        receipt = copies[0]
        if receipt["ledger"] != ref["ledger"] or any(copy != receipt for copy in copies[1:]):
            raise ValueError("Archived copies disagree about the original fit rows or ledger")
        rows = [(tuple(pair), y) for _, pair, y in receipt["rows"]]
        provenance = f"verified classifier-campaign receipt ({digest(archive/'extra_trees'/'training.json.gz')})"
    if len(rows) != expected or any(authorized.get(pair) != y for pair, y in rows):
        raise ValueError("Original ordered RF rows differ from the authorized oracle ledger")
    return rows, authorized, provenance


def dense_vectors(texts, cache, executable, threads):
    key = hash_value(dict(texts=texts, protocol=PROTOCOL, source=digest(HERE / "encoder.py")))
    folder = cache / key
    with output_lock(cache / f"{key}.lock"):
        if not folder.exists():
            start = perf_counter()
            with atomic_directory(folder) as stage:
                save(stage / "texts.json", texts)
                subprocess.run([str(executable), str(HERE / "encoder.py"), "--texts", str(stage / "texts.json"),
                                "--models", str(cache / "model"), "--out", str(stage / "embeddings.npy"),
                                "--threads", str(threads)], check=True)
                (stage / "texts.json").unlink()
                save(stage / "timing.json", {"seconds": perf_counter()-start})
                save_index(stage, key)
        validate_index(folder, key)
        vectors = np.load(folder / "embeddings.npy", allow_pickle=False)
        if vectors.shape != (len(texts), PROTOCOL["embedding_size"]) or not np.isfinite(vectors).all():
            raise ValueError("Cached embedding matrix does not align with serialized records")
    return vectors, dict(key=key, artifact_sha256=digest(folder / "embeddings.npy"),
                         original_seconds=load(folder / "timing.json")["seconds"])


def downstream(components, entities, graphs, clusters, job, oracle, model, matrix, edge_data):
    import graphcr_incumbent as incumbent
    import partition_refinement as refinement
    from graphCR.feature_generation.constant import FEATURE_VECTOR
    settings = job["config"]
    options = {k: settings[k] for k in ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain")}
    options["models"] = tuple(refinement.EvidenceModel(**m) for m in settings["models"])
    original = [edge[FEATURE_VECTOR] for edge in edge_data]
    for edge, features in zip(edge_data, matrix):
        edge[FEATURE_VECTOR] = features
    try:
        predictions = GraphPredictions(model, matrix)
        with (
            patch.object(incumbent, "observed_components", return_value=iter(components)),
            patch.object(incumbent, "train_incumbent", return_value=(predictions, {})),
        ):
            regions, _ = incumbent.make_regions(entities, graphs, clusters, job, oracle)
        predictions.verify_complete()
    finally:
        for edge, original_features in zip(edge_data, original):
            edge[FEATURE_VECTOR] = original_features
    graphcr = incumbent.incumbent_partition(regions)
    robust, decisions = refinement.refine(regions, settings["seed"], criterion="robust", **options)
    return graphcr, robust, decisions, predictions.scores[:, 1]


def run(name, output, cache, encoder, threads, selected):
    import graphcr_incumbent as incumbent
    from graphCR.data.test_data import famer_constant, reader
    from graphCR.feature_generation.constant import FEATURE_VECTOR
    bundle = REPLACEMENT / "bundle"
    manifest, previous_freeze = frozen_inputs(REFS, bundle)
    release = load(RELEASE)
    ref = baseline(REFS, manifest, name)
    job = ref["job"]
    seed = job["config"]["seed"]
    registered = {j["id"]: j for j in plan()}[name.rsplit("_", 1)[0]+"_31"]
    if (job["code"] != registered["code"] or job["code"] != release["scientific_source"]
            or digest(RELEASE) != manifest["release_sha256"]
            or digest(REFS/"input_order.json") != manifest["input_order_sha256"]):
        raise ValueError("Frozen GraphCR, V1 or input provenance differs")
    for package in ("numpy", "networkx", "scipy", "scikit-learn"):
        if version(package) != job["software"][package]:
            raise ValueError(f"Original scientific dependency differs: {package}")
    key = hash_value(dict(source={file: digest(HERE/file) for file in
                                  ("run.py", "features.py", "encoder.py", "protocol.json")},
                          original=previous_freeze, baseline=digest(REFS/name/"baseline.json")))
    folder = output/name
    with output_lock(folder/"worker.lock"):
        pending = []
        for arm in selected:
            if (folder/arm).exists():
                validate_index(folder/arm, key)
            else:
                pending.append(arm)
        if not pending:
            return
        root = graph_directory(job, REFS)
        if graph_input_hash(root) != job["input_graph_checksum"]:
            raise ValueError("Original graph input hash differs")
        start = perf_counter()
        incumbent.seed_learning(seed)
        entities, graphs, clusters = read_ordered(reader, job, root, REFS)
        components = feature_components(job, graphs, clusters, REFS/name/"filtered.jsonl.gz",
                                        ref["cached_features_sha256"])
        captured = load(bundle/"training.json")[name]
        params, params_source = forest_parameters(name, captured, release, seed)
        samples, authorized, training_source = fit_rows(name, ref, captured, previous_freeze)
        prepared_seconds = perf_counter()-start
        edges = [(u, v, d) for g, _ in components for u, v, d in g.edges(data=True)]
        edge_data = [d for _, _, d in edges]
        graph_features = np.asarray([d[FEATURE_VECTOR] for d in edge_data])
        edge_index = {tuple(sorted((u, v))): i for i, (u, v, _) in enumerate(edges)}
        if len(edge_index) != len(edges):
            raise ValueError("Repeated edge in the filtered graph")
        samples_at = [edge_index[p] for p, _ in samples]
        y = np.asarray([label for _, label in samples])
        feature_digest = sha256()
        feature_digest.update(repr(graph_features.shape).encode())
        feature_digest.update(graph_features.astype("<f8", copy=False).tobytes())
        feature_digest.update(repr([(u, v) for u, v, _ in edges]).encode())
        feature_hash = feature_digest.hexdigest()
        if set(y) != {0, 1}:
            raise ValueError("RF fit rows must contain both classes")
        texts, idx = documents(entities, job["dataset"].split("_")[0])
        positions = np.asarray([(idx[u], idx[v]) for u, v, _ in edges], dtype=np.int32)
        del edge_index
        oracle = incumbent.OracleLedger(None, 2000)
        oracle.answers = authorized

        def reject_oracle(*args):
            raise RuntimeError("Fixed-ledger experiment attempted a new query")

        oracle.ask = reject_oracle
        for arm in pending:
            started = perf_counter()
            info = {}
            if arm == "graph_only":
                matrix = graph_features
            else:
                if arm == "minilm":
                    vectors, info = dense_vectors(texts, cache, encoder, threads)
                else:
                    vectors = lexical_vectors(texts)
                matrix = np.column_stack((graph_features, edge_cosine(vectors, positions)))
                del vectors
            evidence_seconds = perf_counter()-started
            started = perf_counter()
            model = RandomForestClassifier(**params)
            model.fit(matrix[samples_at], y)
            fit_seconds = perf_counter()-started
            started = perf_counter()
            first, final, decisions, probabilities = downstream(
                components, entities, graphs, clusters, job, oracle,
                BinaryModel("rf", model, matrix.shape[1]), matrix, edge_data)
            repair_seconds = perf_counter()-started
            gold = {u:e.properties[famer_constant.REC_ID] for u, e in entities.items()}
            metrics = {kind: independent_metrics(p, gold) for kind, p in (("graphcr", first), ("robust", final))}
            if metrics["graphcr"] != pair_metrics(first, gold) or metrics["robust"] != pair_metrics(final, gold):
                raise ValueError("Independent pair counts disagree")
            if len(oracle.answers) != 2000 or metrics["robust"]["tp"]+metrics["robust"]["fn"] != (
                    ref["arms"]["robust"]["tp"]+ref["arms"]["robust"]["fn"]):
                raise ValueError("Evaluation population or oracle budget changed")
            receipt = dict(id=name, arm=arm, seed=seed, dataset=job["dataset"], threshold=job["threshold"],
                           metrics=metrics, historical=ref["arms"], params=params, params_source=params_source,
                           training_source=training_source, training_rows_sha256=hash_value(samples),
                           identity=key, input_graph_sha256=job["input_graph_checksum"], feature_sha256=feature_hash,
                           oracle_sha256=hash_value(ref["ledger"]), oracle_labels=2000, new_queries=0,
                           fitted_rows=len(y), edge_count=len(edges), feature_count=matrix.shape[1],
                           records=len(entities), unique_texts=len(texts), records_with_text=sum(bool(texts[i]) for i in idx.values()),
                           prepared_seconds=prepared_seconds, evidence_seconds=evidence_seconds,
                           fit_seconds=fit_seconds, repair_seconds=repair_seconds, embedding=info)
            with atomic_directory(folder/arm) as stage:
                dump(model, stage/"rf.joblib", compress=3)
                save_gzip(stage/"graphcr.json.gz", first)
                save_gzip(stage/"v1.json.gz", final)
                save_gzip(stage/"decisions.json.gz", decisions)
                np.savez_compressed(stage/"retained_edges.npz",
                                    probability=probabilities,
                                    text_cosine=matrix[:, -1] if arm != "graph_only" else np.empty(0))
                save(stage/"result.json", receipt)
                save_index(stage, key)
            print(f"{name} {arm}: GraphCR={metrics['graphcr']['f1']:.6f}, V1={metrics['robust']['f1']:.6f}", flush=True)


def audit(name, output):
    from graphCR.data.test_data import famer_constant, reader
    manifest, _ = frozen_inputs(REFS, REPLACEMENT / "bundle")
    ref = baseline(REFS, manifest, name)
    job = ref["job"]
    root = graph_directory(job, REFS)
    if graph_input_hash(root) != job["input_graph_checksum"]:
        raise ValueError("Input graph identity changed")
    import graphcr_incumbent as incumbent
    incumbent.seed_learning(job["config"]["seed"])
    entities, _, _ = read_ordered(reader, job, root, REFS)
    gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
    results = {}
    for arm in ARMS:
        directory = output/name/arm
        row = load(directory/"result.json")
        validate_index(directory, row["identity"])
        metrics = {k: independent_metrics(load_gzip(directory/file), gold)
                   for k, file in (("graphcr", "graphcr.json.gz"), ("robust", "v1.json.gz"))}
        if (metrics != row["metrics"] or row["oracle_sha256"] != hash_value(ref["ledger"])
                or row["oracle_labels"] != 2000 or row["new_queries"] != 0):
            raise ValueError(f"Independent audit failed for {arm}")
        results[arm] = row
    for field in ("params", "identity", "fitted_rows", "oracle_sha256", "edge_count", "feature_sha256",
                  "training_rows_sha256"):
        if any(row[field] != results["graph_only"][field] for row in results.values()):
            raise ValueError(f"Unmatched experimental arm: {field}")
    save(output/name/"audit.json", dict(status="verified", id=name, arms=results))
    print(f"{name}: independently scored three GraphCR and three V1 partitions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "run", "audit"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--cache", type=Path, default=ROOT/"tmp/graphcr-edge-embeddings")
    parser.add_argument("--encoder", type=Path, default=ROOT/"tmp/graphcr-text-encoder/Scripts/python.exe")
    parser.add_argument("--encoder-threads", type=int, default=4)
    parser.add_argument("--arm", choices=ARMS)
    cli = parser.parse_args()
    jobs = [j["id"] for j in load(REFS/"manifest.json")["jobs"]]
    if cli.mode == "list":
        print(*jobs, sep="\n")
    elif cli.job not in jobs or cli.encoder_threads < 1:
        parser.error("Select one listed graph and seed, and a positive encoder thread count")
    elif cli.mode == "audit":
        audit(cli.job, cli.out)
    else:
        run(cli.job, cli.out, cli.cache, cli.encoder, cli.encoder_threads, [cli.arm] if cli.arm else ARMS)
