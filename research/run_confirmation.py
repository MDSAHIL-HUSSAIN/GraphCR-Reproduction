"""Run the frozen 39-pair GraphCR confirmation with durable instrumented artifacts."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter, time

from run_experiments import HERE, ROOT, hash_value, input_hash, load, save
from run_partition_refinement import CONFIG, environment, plan, same_record_metrics

OUT = HERE / "confirmation_runs"
DEV = HERE / "refinement_runs"
REPORT = HERE / "reports" / "COMPLETE_SCIENTIFIC_VALIDATION.json"
SEEDS = (41, 59, 71)
ARMS = ("graphcr", "single_model", "robust")
GIB = 1024 ** 3


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def identities(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*")
            if p.is_file() and p.name != "index.json"}


def frozen_environment():
    env = environment()
    env["LOKY_MAX_CPU_COUNT"] = "1"
    return env


def manifest():
    development = load(DEV / "manifest.json")
    reference = load(REPORT)
    if (digest(CONFIG) != reference["frozen_config_sha256"]
            or digest(DEV / "manifest.json") != reference["frozen_manifest_sha256"]
            or development != plan() or development[0]["code"] != reference["code"]):
        raise RuntimeError("The original configuration, scientific source or environment changed")
    code = {name: digest(HERE / name) for name in (
        "run_confirmation.py", "confirmation_capture.py", "confirmation_scheduler.py",
        "confirmation_analysis.py")}
    dependencies = {name: version(name) for name in (
        "joblib", "threadpoolctl", "PyYAML", "pandas", "matplotlib")}
    deterministic = {key: frozen_environment()[key] for key in (
        "PYTHONHASHSEED", "GRAPHCR_INNER_JOBS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "LOKY_MAX_CPU_COUNT")}
    wdc_provenance = {"trace_sha256": digest(ROOT / "checkpoints/wdc_active_learning_trace.json"),
                      "upstream_task_sha256": input_hash(
                          ROOT / "data/raw/ALMSER/benchmark_tasks/lspc_computers"),
                      "upstream_supervised_pairs": 1000,
                      "fixed_graph_gold_conditioned_population": True}
    jobs = []
    for entry in development:
        for seed in SEEDS:
            job = {k: v for k, v in entry.items() if k not in ("config_hash", "id")}
            job.update(id=f"{entry['dataset']}_{entry['threshold']}_{seed}",
                       config={**entry["config"], "seed": seed}, evaluation="paired_confirmation")
            job["learning_cache_key"] = hash_value({
                "job": job, "environment": deterministic, "runtime": dependencies,
                "platform": platform.platform(), "capture_format": 1,
                "learning_observer": code["confirmation_capture.py"]})
            job["config_hash"] = hash_value(job)
            jobs.append(job)
    if len(jobs) != 39 or len({j["config_hash"] for j in jobs}) != 39:
        raise RuntimeError("Expected 39 distinct paired jobs")
    return {"schema": 1, "seeds": list(SEEDS), "development_seed": 31,
            "development": {p.name: digest(p) for p in
                            (REPORT, REPORT.with_suffix(".md"), REPORT.with_suffix(".csv"))},
            "frozen_config_sha256": digest(CONFIG), "development_manifest_sha256": digest(DEV / "manifest.json"),
            "source": development[0]["code"], "instrumentation": code, "software": dependencies,
            "platform": platform.platform(), "execution_environment": deterministic,
            "primary": "robust minus paired GraphCR", "secondary": "single minus paired GraphCR and robust minus single",
            "wdc_provenance": wdc_provenance, "jobs": jobs,
            "external_cache": "Local and cloud reproduction shards have no compatible trained models, "
                              "edge scores and ledgers. Reuse only verified confirmation checkpoints."}


@contextmanager
def exclusive(path):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def folders(job):
    return OUT / "checkpoints" / job["learning_cache_key"], OUT / "results" / job["id"]


def validate_index(directory, key, verify=True):
    index = load(directory / "index.json")
    if index["key"] != key:
        raise ValueError(f"Identity mismatch at {directory}")
    if verify and identities(directory) != index["files"]:
        raise ValueError(f"Artifact checksum mismatch at {directory}")
    return index


def complete(job, verify=True):
    cache, result = folders(job)
    if not (result / "index.json").is_file():
        return False
    checkpoint = validate_index(cache, job["learning_cache_key"], verify)
    index = validate_index(result, job["config_hash"], verify)
    audit = load(result / "audit.json")
    if (index.get("checkpoint_index_sha256") != digest(cache / "index.json")
            or audit.get("status") != "verified" or audit["config_hash"] != job["config_hash"]
            or checkpoint["input_graph_checksum"] != job["input_graph_checksum"]):
        raise ValueError(f"Unverified completion at {result}")
    return True


@contextmanager
def atomic_directory(destination):
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.partial")
    temporary.mkdir(parents=True, exist_ok=False)
    try:
        yield temporary
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def save_gzip(path, value):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)


def load_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_index(staging, key, **fields):
    hashes = identities(staging)
    for name in hashes:
        with (staging / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    save(staging / "index.json", {"key": key, "files": hashes, **fields})


def learn(job, cache, stage):
    from joblib import dump
    from graphCR.data.test_data import famer_constant, reader
    import graphcr_incumbent as incumbent
    from confirmation_capture import LearningCapture, json_lines

    started = perf_counter()
    stage("reading_input")
    incumbent.seed_learning(job["config"]["seed"])
    entities, graphs, clusters = reader.read_data(str(ROOT / job["input_graph"]), job["noise_ratio"])
    gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
    oracle = incumbent.OracleLedger(lambda u, v: gold[u] == gold[v], job["config"]["labeling_budget"])
    input_time = perf_counter() - started
    with atomic_directory(cache) as staging:
        with json_lines(staging / "graph_and_learning.jsonl.gz") as event:
            capture = LearningCapture(event, stage, lambda model: dump(
                model, staging / "classifier.joblib", compress=3))
            capture.raw_graphs(entities, graphs)
            with capture.install(oracle):
                regions, learning = incumbent.make_regions(entities, graphs, clusters, job, oracle)
                capture.mark("checkpoint")
        del entities, graphs, clusters
        learning["stage_seconds_excluding_capture_io"] = {
            "input": input_time, **{k: v for k, v in capture.times.items() if k != "checkpoint"}}
        learning["acquisition_elapsed_including_capture"] = perf_counter() - started
        labels = [[*pair, label] for pair, label in oracle.answers.items()]
        save_gzip(staging / "oracle.json.gz", {"unique_answers": labels, "calls": capture.calls})
        save_gzip(staging / "incumbent.json.gz", incumbent.incumbent_partition(regions))
        dump(regions, staging / "region_inputs.joblib", compress=3)
        save(staging / "learning.json", learning)
        save_index(staging, job["learning_cache_key"], input_graph_checksum=job["input_graph_checksum"],
                   filtered_graph_features_order_and_predictions_sha256=digest(
                       staging / "graph_and_learning.jsonl.gz"),
                   incumbent_sha256=digest(staging / "incumbent.json.gz"))
    return regions, gold


def refine_arm(job, name, regions, work):
    from confirmation_capture import RefinementCapture, json_lines
    import partition_refinement as refinement

    arm = work / name
    arm_key = hash_value([job["config_hash"], name])
    if arm.exists():
        validate_index(arm, arm_key)
        return load_gzip(arm / "partition.json.gz"), load(arm / "decisions.json")
    cfg = job["config"]
    options = {k: cfg[k] for k in ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain")}
    options["models"] = tuple(refinement.EvidenceModel(**fields) for fields in cfg["models"])
    with atomic_directory(arm) as staging:
        started = perf_counter()
        with json_lines(staging / "bank_and_scores.jsonl.gz") as event:
            capture = RefinementCapture(event)
            with capture.install():
                partition, decisions = refinement.refine(
                    regions, cfg["seed"], **options, criterion="single" if name == "single_model" else name)
        elapsed = perf_counter() - started
        decisions.update(capture_counts=dict(capture.counts), seconds_including_capture=elapsed,
                         seconds_excluding_capture_write=elapsed - capture.seconds)
        save_gzip(staging / "partition.json.gz", partition)
        save(staging / "decisions.json", decisions)
        save_index(staging, arm_key)
    return partition, decisions


def worker(job_id):
    from joblib import load as joblib_load
    import matplotlib
    matplotlib.use("Agg")
    from confirmation_analysis import audit_job

    frozen = load(OUT / "manifest.json")
    for key, value in frozen["execution_environment"].items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"Worker environment mismatch: {key}")
    job = next(j for j in frozen["jobs"] if j["id"] == job_id)
    if frozen != manifest():
        raise RuntimeError("Frozen provenance differs from worker environment")
    cache, result = folders(job)
    work = OUT / "arm_checkpoints" / job_id
    started = perf_counter()
    stage_file = OUT / "worker_state" / f"{job_id}.json"

    def stage(label):
        print(label, flush=True)
        save(stage_file, {"id": job_id, "pid": os.getpid(), "stage": label, "updated_epoch": time()})

    with exclusive(OUT / "locks" / f"{job_id}.lock"):
        if complete(job):
            return
        if input_hash(ROOT / job["input_graph"]) != job["input_graph_checksum"]:
            raise ValueError("Frozen input checksum mismatch")
        reused = cache.exists()
        if reused:
            from reports.audit_partition_refinement import dataset_files

            validate_index(cache, job["learning_cache_key"])
            regions = joblib_load(cache / "region_inputs.joblib")
            gold, *_ = dataset_files(ROOT / job["input_graph"], job["config"]["seed"])
        else:
            regions, gold = learn(job, cache, stage)
        baseline = load_gzip(cache / "incumbent.json.gz")
        partitions = {"graphcr": baseline}
        decisions = {}
        for name in ARMS[1:]:
            stage(name)
            partitions[name], decisions[name] = refine_arm(job, name, regions, work)
        stage("independent_audit")
        scores = same_record_metrics(*(partitions[a] for a in ARMS), gold)
        del gold
        with atomic_directory(result) as staging:
            for name in ARMS[1:]:
                for path in (work / name).iterdir():
                    if path.name != "index.json":
                        target = staging / name / path.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.link(path, target)
            raw = {"job": job, "arms": scores, "learning": load(cache / "learning.json"),
                   "refinement": {name: {k: v for k, v in data.items() if k != "edits"}
                                  for name, data in decisions.items()},
                   "additional_refinement_oracle_queries": 0, "reused_learning": reused,
                   "worker_seconds_before_audit": perf_counter() - started}
            save(staging / "metrics.json", raw)
            save(staging / "audit.json", audit_job(job, cache, staging, partitions, regions, raw))
            save_index(staging, job["config_hash"], checkpoint_index_sha256=digest(cache / "index.json"))
        stage("completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--schedule", action="store_true")
    actions.add_argument("--retry-failed", action="store_true")
    actions.add_argument("--worker", metavar="JOB")
    actions.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.prepare:
        proposed = manifest()
        path = OUT / "manifest.json"
        with exclusive(OUT / "campaign.lock"):
            if path.exists() and proposed != load(path):
                raise RuntimeError("Preserve the existing campaign. Frozen manifest differs.")
            if not path.exists():
                save(path, proposed)
            for row in load(DEV / "manifest.json"):
                if input_hash(ROOT / row["input_graph"]) != row["input_graph_checksum"]:
                    raise RuntimeError(f"Input changed: {row['input_graph']}")
        print(f"Verified {len(proposed['jobs'])} frozen jobs at {path}")
    elif args.analyze:
        from confirmation_analysis import analyze
        return analyze()
    else:
        from confirmation_scheduler import schedule
        return schedule(retry=args.retry_failed)
    return 0


if __name__ == "__main__":
    # Scheduler, analysis and workers must share the same module constants.
    sys.modules["run_confirmation"] = sys.modules[__name__]
    raise SystemExit(main())
