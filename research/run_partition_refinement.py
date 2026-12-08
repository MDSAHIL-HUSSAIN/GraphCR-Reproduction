"""Explicitly launch paired GraphCR development runs in an isolated result directory."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from run_experiments import HERE, ROOT, input_hash, hash_value, load, pair_metrics, save

CONFIG = HERE / "configs" / "partition_refinement.json"
DEFAULT_OUTPUT = HERE / "refinement_runs"


def plan():
    import yaml
    from scripts.generate_manifest import BEST_STRATEGY, FEATURES

    config = load(CONFIG)
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(
        encoding="utf-8"))
    code = {
        file: hashlib.sha256((HERE / file).read_bytes()).hexdigest()
        for file in ("partition_refinement.py", "graphcr_incumbent.py",
                     "run_partition_refinement.py", "run_experiments.py")
    }
    vendor = ROOT / "vendor" / "graphCR" / "graphCR"
    code["vendor"] = hash_value({
        p.relative_to(vendor).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in vendor.rglob("*.py")
    })
    software = {name: version(name) for name in ("numpy", "networkx", "scikit-learn", "scipy")}
    software["python"] = platform.python_version()
    jobs = []
    for row in manifest["experiments"]:
        if row.get("group") != "E01":
            continue
        dataset, threshold = row["dataset"], row["threshold"]
        job = {k: row[k] for k in ("dataset", "threshold", "input_graph", "input_graph_checksum",
                                    "initial_training_size", "iteration_budget",
                                    "bootstrap_classifier_count")}
        job.update(id=f"{dataset}_{threshold}_{config['seed']}", config=config, code=code,
                   software=software, selection_strategy=BEST_STRATEGY[dataset], noise_ratio=0.0,
                   feature_combination="f01", graph_features=FEATURES["f01"]["node"],
                   edge_features=FEATURES["f01"]["edge"], oracle_type="perfect",
                   evaluation="paired_development")
        jobs.append({**job, "config_hash": hash_value(job)})
    if len(jobs) != 13 or len({job["id"] for job in jobs}) != 13:
        raise RuntimeError("Expected 13 full graph configurations")
    return jobs


def same_record_metrics(incumbent, control, refined, gold):
    return {key: pair_metrics(partition, gold) for key, partition in
            (("graphcr", incumbent), ("single_model", control), ("robust", refined))}


def compare(job, region_list, label_count, gold):
    from graphcr_incumbent import incumbent_partition
    from partition_refinement import EvidenceModel, refine

    config = job["config"]
    opts = {key: config[key] for key in ("draws", "exact_limit", "restarts",
                                         "sweeps", "minimum_gain")}
    opts["models"] = tuple(EvidenceModel(**fields) for fields in config["models"])
    incumbent = incumbent_partition(region_list)
    arms = {"graphcr": incumbent}
    logs = {}
    times = {}
    for key, criterion in (("single_model", "single"), ("robust", "robust")):
        started = perf_counter()
        arms[key], logs[key] = refine(region_list, config["seed"], criterion=criterion, **opts)
        times[key] = perf_counter() - started
    result = same_record_metrics(arms["graphcr"], arms["single_model"], arms["robust"], gold)
    deltas = {key: {metric: result[key][metric] - result["graphcr"][metric]
                     for metric in ("f1", "tp", "fp", "fn")}
              for key in ("single_model", "robust")}
    return {"arms": result, "delta_vs_graphcr": deltas, "labels_used": label_count,
            "refinement_oracle_queries": 0, "refinement_seconds": times}, arms, logs


def run_job(job, out):
    import matplotlib
    matplotlib.use("Agg")
    from graphCR.data.test_data import famer_constant, reader
    from graphcr_incumbent import OracleLedger, make_regions, seed_learning

    record_path = out / "raw" / f"{job['id']}.json"
    artifact_path = out / "raw" / f"{job['id']}.artifacts.json"
    if record_path.exists():
        previous = load(record_path)
        if previous.get("config_hash") != job["config_hash"]:
            raise RuntimeError(f"Existing result uses a different configuration: {record_path}")
        if previous.get("status") == "completed":
            if load(artifact_path)["config_hash"] != job["config_hash"]:
                raise RuntimeError("Artifact identity does not match the completed result")
            return previous
    started = perf_counter()
    folder = ROOT / job["input_graph"]
    if input_hash(folder) != job["input_graph_checksum"]:
        raise RuntimeError(f"Graph checksum mismatch: {folder}")
    seed_learning(job["config"]["seed"])
    entities, graphs, clusters = reader.read_data(str(folder), job["noise_ratio"])
    gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
    oracle = OracleLedger(lambda u, v: gold[u] == gold[v], job["config"]["labeling_budget"])
    regions, learning = make_regions(entities, graphs, clusters, job, oracle)
    del entities, graphs, clusters
    incumbent_seconds = perf_counter() - started
    scores, arms, logs = compare(job, regions, len(oracle.answers), gold)
    save(artifact_path, {"config_hash": job["config_hash"], "partitions": arms,
                         "queried_labels": [[*pair, value] for pair, value in oracle.answers.items()],
                         "decision_logs": logs})
    result = {**job, **scores, "learning": learning, "status": "completed", "records": len(gold),
              "incumbent_seconds_including_input": incumbent_seconds,
              "runtime_seconds": perf_counter() - started}
    save(record_path, result)
    print(json.dumps({"id": job["id"], "f1": {k: v["f1"] for k, v in scores["arms"].items()},
                      "labels": len(oracle.answers)}), flush=True)
    return result


def environment():
    env = dict(os.environ, PYTHONHASHSEED="0", GRAPHCR_INNER_JOBS="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = parser.add_mutually_exclusive_group()
    work.add_argument("--all", action="store_true", help="Explicitly start 13 paired development runs")
    work.add_argument("--job", help="Explicitly start one paired development run")
    work.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    jobs = plan()
    out = args.out.resolve()
    if out == HERE or not out.is_relative_to(HERE):
        parser.error("--out must be a run directory inside research/")
    if args.worker:
        if any(os.getenv(k) != v for k, v in environment().items()):
            raise RuntimeError("Use --job or --all to set deterministic worker environment")
        job = next(job for job in jobs if job["id"] == args.worker)
        run_job(job, out)
        return 0
    if not (args.all or args.job):
        print(json.dumps({"mode": "plan_only", "jobs": jobs}, indent=2))
        return 0
    selected = jobs if args.all else [job for job in jobs if job["id"] == args.job]
    if not selected:
        parser.error(f"Unknown job: {args.job}")
    manifest = out / "manifest.json"
    out.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (out / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if manifest.exists() and load(manifest) != jobs:
            raise RuntimeError("Existing manifest differs. Use a new output directory.")
        if not manifest.exists():
            save(manifest, jobs)
        logs = out / "logs"
        logs.mkdir(exist_ok=True)
        failure = []
        for job in selected:
            print(f"Processing {job['id']}", flush=True)
            with (logs / f"{job['id']}.log").open("a", encoding="utf-8") as log:
                result = subprocess.run([sys.executable, "-u", __file__, "--worker", job["id"],
                                         "--out", str(out)], cwd=ROOT, env=environment(),
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                failure.append(job["id"])
        save(out / "last_invocation.json", {"requested": [job["id"] for job in selected],
                                             "failed": failure})
    return int(bool(failure))


if __name__ == "__main__":
    raise SystemExit(main())
