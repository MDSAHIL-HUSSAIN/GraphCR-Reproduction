"""Replay original training samples and replace only the final classifier."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"active_acquisition"), str(HERE.parent)]
import numpy as np
from joblib import dump
import psutil
from cloud_worker import baseline, feature_components, graph_directory, graph_input_hash, independent_metrics
from experiment import load, output_lock, save
from shard_order import read_ordered
from run_confirmation import atomic_directory, digest, save_gzip, save_index, validate_index
from run_experiments import pair_metrics
from models import GraphPredictions, checked_matrix, fit_model


def frozen_inputs(refs, bundle):
    freeze = load(bundle/"freeze.json")
    for name, checksum in freeze["sources"].items():
        if digest(HERE/name) != checksum:
            raise ValueError(f"Frozen source differs: {name}")
    if digest(bundle/"training.json") != freeze["training_sha256"]:
        raise ValueError("Original training receipt differs")
    if digest(refs/"manifest.json") != freeze["reference_manifest_sha256"]:
        raise ValueError("Original baseline manifest differs")
    return load(refs/"manifest.json"), digest(bundle/"freeze.json")


def replay_missing_training(components, ref, expected):
    """Recover a missing ordered sample list from the original acquisition rule."""
    import graphcr_incumbent as incumbent
    from confirmation_capture import LearningCapture
    from graphCR.active_learning import classification

    permitted = {(u,v):y for u,v,y in ref["ledger"]}
    replay = incumbent.OracleLedger(lambda u,v:permitted[tuple(sorted((u,v)))], 2000)
    receipts = []
    capture = LearningCapture(receipts.append, lambda _:None, lambda _:None)
    class ReceiptOnly:
        classes_ = np.array([0,1])

        def get_params(self):
            return {}

    # The final fit has no bearing on the queried sample list.
    with capture.install(replay), patch.object(classification,"train_by_numpy_edges",
                                                return_value=ReceiptOnly()):
        _, properties = incumbent.train_incumbent([g for g,_ in components],ref["job"],replay)
    if ([[*pair,y] for pair,y in replay.answers.items()] != ref["ledger"]
            or properties != expected):
        raise ValueError("Original acquisition replay did not reproduce the frozen WDC receipt")
    training, = [row for row in receipts if row["kind"] == "training"]
    return {"training":training,"properties":properties}


def training_data(components, ref, captured):
    from graphCR.active_learning.selection_methods.farthest_first_selection import graipher
    from graphCR.feature_generation.constant import FEATURE_VECTOR
    job = ref["job"]
    edges, vectors = [], []
    feature_hash = sha256()
    for graph, _ in components:
        for u, v, data in graph.edges(data=True):
            edges.append((u, v))
            vectors.append(data[FEATURE_VECTOR])
    x = checked_matrix(vectors)
    feature_hash.update(repr(x.shape).encode())
    feature_hash.update(x.astype("<f8", copy=False).tobytes())
    feature_hash.update(repr(edges).encode())
    distinct, first = np.unique(x, return_index=True, axis=0)
    representatives = [tuple(sorted(edges[i])) for i in first]
    index = {pair:i for i,pair in enumerate(representatives)}
    ledger = [(tuple(row[:2]), row[2]) for row in ref["ledger"]]
    authorized = dict(ledger)
    if len(authorized) != len(ledger) or len(ledger) != 2000:
        raise ValueError("Expected the exact frozen 2,000-label ledger")
    if captured["training"] is not None:
        samples = [(i, tuple(sorted((u,v))), label)
                   for i,u,v,label in captured["training"]["rows"]]
    else:
        # Only replay the initial seed sampler. The original active rounds are
        # recovered verbatim from the remaining ordered unique ledger entries.
        if captured["properties"]["seed_fallback"]:
            raise ValueError("Fallback warm start requires a captured training receipt")
        seen = {}
        warm_size = min(len(distinct), job["initial_training_size"], 2000)
        for _ in range(64):
            seed_rows = graipher(distinct, warm_size)
            warm = [(int(i), representatives[i], authorized[representatives[i]]) for i in seed_rows]
            seen.update((pair,label) for _,pair,label in warm)
            if len({label for _,_,label in warm}) == 2:
                break
        else:
            raise ValueError("Could not recover the original warm start")
        if list(seen.items()) != ledger[:len(seen)]:
            raise ValueError("Replayed initial queries differ from the original ledger prefix")
        samples = warm + [(index[pair], pair, label) for pair,label in ledger[len(seen):]]
    if len(samples) != captured["properties"]["training_rows"] or any(
            representatives[i] != pair or authorized[pair] != label for i,pair,label in samples):
        raise ValueError("Original final training rows do not match features and oracle answers")
    indices = [i for i,_,_ in samples]
    return distinct[indices], np.asarray([label for _,_,label in samples]), authorized, samples, feature_hash.hexdigest()


def edge_diagnostics(regions, gold, authorized):
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    scores, labels = [], []
    for region in regions:
        for i,j,score in region.edges:
            a,b = region.nodes[i],region.nodes[j]
            if tuple(sorted((a,b))) in authorized:
                continue
            scores.append(score)
            labels.append(gold[a] == gold[b])
    p, y = np.asarray(scores), np.asarray(labels)
    if not len(p):
        return {"unqueried_edges":0}
    pred = p > .5
    tp, fp, fn = map(int, ((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()))
    bins = []
    for i in range(10):
        keep = np.minimum(9, (p*10).astype(int)) == i
        if np.any(keep):
            bins.append([i, int(keep.sum()), float(p[keep].mean()), float(y[keep].mean())])
    return dict(unqueried_edges=len(p), positives=int(y.sum()), tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0, recall=tp/(tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                roc_auc=roc_auc_score(y,p) if len(set(y)) == 2 else None,
                average_precision=average_precision_score(y,p) if y.any() else None,
                brier=brier_score_loss(y,p), log_loss=log_loss(y,p,labels=[0,1]),
                expected_calibration_error=sum(n*abs(a-b) for _,n,a,b in bins)/len(p), bins=bins)


def run(name, refs, bundle, out, validate_only=False, selected=None):
    import graphcr_incumbent as incumbent
    from graphCR.data.test_data import famer_constant, reader
    from graphCR.feature_generation.constant import FEATURE_VECTOR
    import partition_refinement as refinement
    protocol = load(HERE/"protocol.json")
    manifest, frozen = frozen_inputs(refs, bundle)
    ref = baseline(refs, manifest, name)
    job = ref["job"]
    settings = job["config"]
    seed = settings["seed"]
    folder = out/name
    for package in ("numpy", "networkx", "scipy", "scikit-learn"):
        if version(package) != job["software"][package]:
            raise ValueError(f"Original scientific dependency differs: {package}")
    if not validate_only:
        for package, expected in protocol["packages"].items():
            if version(package) != expected:
                raise ValueError(f"Replacement dependency differs: {package}")
    with output_lock(folder/"worker.lock"):
        kinds = list(protocol["models"]) if selected is None else [selected]
        if not validate_only:
            for kind in list(kinds):
                if (folder/kind).exists():
                    validate_index(folder/kind, frozen)
                    kinds.remove(kind)
            if not kinds:
                return
        root = graph_directory(job, refs)
        if graph_input_hash(root) != job["input_graph_checksum"]:
            raise ValueError("Input graph bytes differ from the frozen baseline")
        if digest(refs/"input_order.json") != manifest["input_order_sha256"]:
            raise ValueError("Input shard order differs from the frozen baseline")
        start = perf_counter()
        incumbent.seed_learning(seed)
        entities, graphs, clusters = read_ordered(reader, job, root, refs)
        components = feature_components(job, graphs, clusters, refs/name/"filtered.jsonl.gz",
                                        ref["cached_features_sha256"])
        feature_seconds = perf_counter()-start
        captured = load(bundle/"training.json")[name]
        if captured["training"] is None and captured["properties"]["training_rows"] != 2000:
            captured = replay_missing_training(components, ref, captured["properties"])
        x, y, authorized, samples, featured = training_data(components, ref, captured)
        print(f"{name}: {len(samples)} exact original training rows, {len(authorized)} authorized labels, "
              f"{x.shape[1]} features, preparation {feature_seconds:.2f}s", flush=True)
        if validate_only:
            return
        receipt = dict(feature_sha256=featured, reference_sha256=digest(refs/name/"baseline.json"),
                       input_graph_checksum=job["input_graph_checksum"], original_config_hash=ref["baseline_config_hash"],
                       cached_features_sha256=ref["cached_features_sha256"], supervised_rows=len(samples),
                       oracle_labels=2000, new_queries=0, components=len(components), feature_seconds=feature_seconds)
        oracle = incumbent.OracleLedger(None, 2000)
        oracle.answers = authorized
        def reject_query(*args):
            raise RuntimeError("Fixed-ledger worker attempted an oracle query")
        oracle.ask = reject_query
        opts = {k:settings[k] for k in ("draws","exact_limit","restarts","sweeps","minimum_gain")}
        opts["models"] = tuple(refinement.EvidenceModel(**m) for m in settings["models"])
        features = checked_matrix([d[FEATURE_VECTOR] for g,_ in components for _,_,d in g.edges(data=True)])
        for kind in kinds:
            start = perf_counter()
            model = fit_model(kind, protocol["models"][kind], seed, x, y)
            fit = perf_counter()-start
            start = perf_counter()
            predicted = GraphPredictions(model, features)
            # Keep frozen original resolution and Region construction intact.
            with patch.object(incumbent, "observed_components", return_value=iter(components)), \
                    patch.object(incumbent, "train_incumbent", return_value=(predicted, {})):
                regions,_ = incumbent.make_regions(entities, graphs, clusters, job, oracle)
            predicted.verify_complete()
            initial = incumbent.incumbent_partition(regions)
            inference = perf_counter()-start
            start = perf_counter()
            refined,decisions = refinement.refine(regions, seed, criterion="robust", **opts)
            refine_time = perf_counter()-start
            # Benchmark truth is read only after the two partitions are complete.
            gold = {u:e.properties[famer_constant.REC_ID] for u,e in entities.items()}
            original = independent_metrics(initial, gold)
            final = independent_metrics(refined, gold)
            if original != pair_metrics(initial, gold) or final != pair_metrics(refined, gold):
                raise ValueError("Independent pair counting disagrees")
            memory = psutil.Process().memory_info()
            if hasattr(memory, "peak_wset"):
                peak = memory.peak_wset
            else:
                import resource
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            result = dict(id=name,dataset=job["dataset"],threshold=job["threshold"],seed=seed,model=kind,
                          baseline=ref["arms"],graphcr=original,robust=final,records=len(gold),**receipt,
                          fit_seconds=fit,inference_resolution_seconds=inference,refine_seconds=refine_time,
                          peak_worker_bytes=peak,edge_diagnostics=edge_diagnostics(regions,gold,authorized))
            with atomic_directory(folder/kind) as stage:
                dump(model.estimator, stage/"classifier.joblib", compress=3)
                save_gzip(stage/"graphcr.json.gz", initial)
                save_gzip(stage/"v1.json.gz", refined)
                save_gzip(stage/"decisions.json.gz", decisions)
                save_gzip(stage/"training.json.gz", dict(rows=samples, ledger=ref["ledger"]))
                save(stage/"result.json", result)
                save_index(stage,frozen)
            print(f"{name} {kind}: GraphCR F1={original['f1']:.6f}, +V1={final['f1']:.6f}, "
                  f"model={fit:.2f}s, inference+resolution={inference:.2f}s, V1={refine_time:.2f}s",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("refs","bundle","out"):
        parser.add_argument(f"--{arg}",type=Path,required=True)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--model")
    parser.add_argument("id")
    args = parser.parse_args()
    run(args.id,args.refs,args.bundle,args.out,args.validate_only,args.model)
