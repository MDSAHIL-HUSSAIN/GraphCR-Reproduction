"""Run a matched original versus partition-aware GraphCR experiment."""
from contextlib import ExitStack, contextmanager
import argparse
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_experiments import ROOT, hash_value, input_hash, load, save
from run_partition_refinement import compare, environment, plan

OUT = HERE/"runs"
PROTOCOL = HERE/"protocol.json"
POLICIES = ("original", "partition_aware")


def specification(graph, seed):
    job = {**graph, "id": f"{graph['id'].rsplit('_', 1)[0]}_{seed}",
           "config": {**graph["config"], "seed": seed}}
    job.pop("config_hash")
    job["acquisition_experiment"] = load(PROTOCOL)
    job["acquisition_source"] = {
        name: input_hash_file(HERE/name) for name in ("experiment.py", "selector.py", "protocol.json")
    }
    job["config_hash"] = hash_value(job)
    return job


def input_hash_file(path):
    from hashlib import sha256
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def use_acquisition(incumbent, components, policy, selector, oracle, warm_start, validate_warm=None):
    """Instrument the frozen call site for the duration of a single learner."""
    from graphCR.active_learning.selection_methods import bootstrap

    def wrap(original):
        def select(*args, **kwargs):
            if not warm_start:
                warm_start.extend([*pair, answer] for pair, answer in oracle.answers.items())
                if validate_warm is not None:
                    validate_warm(warm_start)
            if policy == "original":
                return original(*args, **kwargs)
            return selector.select(*args, **kwargs)
        return select

    with ExitStack() as stack:
        stack.enter_context(patch.object(incumbent, "observed_components", return_value=iter(components)))
        for name in ("bootstrap_selection_edge_wise", "bootstrap_cluster_size_selection_edge_wise"):
            stack.enter_context(patch.object(bootstrap, name, wrap(getattr(bootstrap, name))))
        yield


def result_for(job, folder, policy):
    receipt = folder/f"{policy}.json"
    if not receipt.exists():
        return None
    row = load(receipt)
    artifact = folder/f"{policy}.artifacts.json"
    if (row["config_hash"] != job["config_hash"] or row["policy"] != policy
            or input_hash_file(artifact) != row["artifact_sha256"]):
        raise RuntimeError(f"Stale or corrupt output at {receipt}")
    return row


def run_one(job, out):
    import matplotlib
    matplotlib.use("Agg")
    from graphCR.data.test_data import famer_constant, reader
    import graphcr_incumbent as incumbent
    import numpy as np
    from selector import PartitionAwareSelector

    folder = out/job["id"]
    manifest = folder/"job.json"
    if manifest.exists() and load(manifest) != job:
        raise RuntimeError(f"The output directory contains a different experiment: {manifest}")
    if not manifest.exists():
        save(manifest, job)
    pending = [policy for policy in POLICIES if result_for(job, folder, policy) is None]
    if pending:
        input_dir = ROOT/job["input_graph"]
        if input_hash(input_dir) != job["input_graph_checksum"]:
            raise ValueError("Benchmark graph checksum mismatch")
        started = perf_counter()
        incumbent.seed_learning(job["config"]["seed"])
        entities, graphs, clusters = reader.read_data(str(input_dir), job["noise_ratio"])
        components = list(incumbent.observed_components(graphs, clusters, job))
        feature_seconds = perf_counter() - started
        numpy_state, python_state = np.random.get_state(), random.getstate()
        gold = {u: entity.properties[famer_constant.REC_ID] for u, entity in entities.items()}
        for policy in pending:
            started = perf_counter()
            np.random.set_state(numpy_state)
            random.setstate(python_state)
            oracle = incumbent.OracleLedger(lambda u, v: gold[u] == gold[v], job["config"]["labeling_budget"])
            selector = PartitionAwareSelector(components, job["acquisition_experiment"]["shortlist_multiplier"])
            warm_start = []
            with use_acquisition(incumbent, components, policy, selector, oracle, warm_start):
                regions, learning = incumbent.make_regions(entities, graphs, clusters, job, oracle)
            if not warm_start:
                warm_start.extend([*pair, answer] for pair, answer in oracle.answers.items())
            learning_seconds = perf_counter()-started
            scores, partitions, logs = compare(job, regions, len(oracle.answers), gold)
            artifact = folder/f"{policy}.artifacts.json"
            save(artifact, dict(config_hash=job["config_hash"], warm_start=warm_start,
                                queried_labels=[[*pair, y] for pair, y in oracle.answers.items()],
                                partitions=partitions, refinement_logs=logs, acquisition_rounds=selector.rounds))
            save(folder/f"{policy}.json",
                 dict(config_hash=job["config_hash"], policy=policy, records=len(gold),
                      warm_start_sha256=hash_value(warm_start), artifact_sha256=input_hash_file(artifact),
                      learning=learning, feature_seconds=feature_seconds, learning_seconds=learning_seconds,
                      **scores))

    control = result_for(job, folder, "original")
    treatment = result_for(job, folder, "partition_aware")
    if (control["labels_used"] != treatment["labels_used"]
            or control["warm_start_sha256"] != treatment["warm_start_sha256"]):
        raise RuntimeError("The two policies did not share a warm start and label count")
    deltas = {arm: {metric: treatment["arms"][arm][metric] - control["arms"][arm][metric]
                    for metric in ("f1", "precision", "recall", "tp", "fp", "fn")}
              for arm in ("graphcr", "robust")}
    result = dict(id=job["id"], dataset=job["dataset"], threshold=job["threshold"],
                  seed=job["config"]["seed"], config_hash=job["config_hash"],
                  labels_used=control["labels_used"], control=control["arms"],
                  partition_aware=treatment["arms"], delta=deltas)
    save(folder/"comparison.json", result)
    return result


@contextmanager
def output_lock(path):
    """Prevent two workers from writing the same comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--job")
    group.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    jobs = [specification(row, args.seed) for row in plan()]
    if not (args.all or args.job or args.worker):
        print("\n".join(job["id"] for job in jobs))
        return
    selected = [job for job in jobs if args.all or (args.job or args.worker) == job["id"]]
    if not selected:
        parser.error("Unknown experiment ID for the selected seed")
    out = args.out.resolve()
    if args.worker:
        job = selected[0]
        with output_lock(out/job["id"]/"run.lock"):
            result = run_one(job, out)
        for arm in ("graphcr", "robust"):
            print(f"{job['id']} {arm} F1 change {100*result['delta'][arm]['f1']:+.4f} pp", flush=True)
        return
    failures = []
    for job in selected:
        run = subprocess.run([sys.executable, "-B", "-u", __file__, "--worker", job["id"],
                              "--seed", str(args.seed), "--out", str(out)], env=environment(), check=False)
        if run.returncode:
            failures.append(job["id"])
    if failures:
        raise SystemExit(f"Failed experiments: {', '.join(failures)}")


if __name__ == "__main__":
    main()

