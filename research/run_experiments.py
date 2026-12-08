"""Run or resume the 13 full-data Impact GraphCR experiments on Windows."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import comb
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, sleep, time
import traceback

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = HERE / "configs" / "initial_evaluation.json"
MANIFEST = HERE / "checkpoints" / "manifest.json"
PROGRESS = HERE / "checkpoints" / "progress.json"
RESULTS = HERE / "results" / "raw"
LOGS = HERE / "logs"
sys.path[:0] = [str(ROOT), str(ROOT / "vendor" / "graphCR")]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(6):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * (attempt + 1))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_value(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def source_hash():
    names = ("impact_graphcr.py", "run_experiments.py")
    return hash_value({name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                       for name in names})


def make_manifest():
    from importlib.metadata import version
    import yaml
    baseline = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(
        encoding="utf-8"))
    config = load(CONFIG)
    if config["observed_pilot"] + config["missing_pilot"] > config["labeling_budget"]:
        raise ValueError("Pilot exceeds label budget")
    impl = source_hash()
    deps = {name: version(name) for name in ("numpy", "scikit-learn", "networkx", "psutil")}
    reader_dir = ROOT / "vendor" / "graphCR" / "graphCR"
    reader_hash = hash_value({
        path.relative_to(reader_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in reader_dir.rglob("*.py")
    })
    jobs = []
    for row in baseline["experiments"]:
        if row.get("group") != "E01":
            continue
        for seed in config["seeds"]:
            job = {key: row[key] for key in ("dataset", "threshold", "input_graph",
                                              "input_graph_checksum")}
            job.update(config={**config, "seed": seed}, implementation_hash=impl,
                       reader_hash=reader_hash, python=platform.python_version(), dependencies=deps)
            job_id = f"{row['dataset']}_{row['threshold']}_{seed}"
            jobs.append({**job, "id": job_id, "config_hash": hash_value(job)})
    if len(jobs) != 13 or len({job["id"] for job in jobs}) != 13:
        raise RuntimeError("Expected exactly 13 unique initial full-graph jobs")
    order = {"wdc": 0, "musicbrainz": 1, "dexter_c100": 2, "dexter_c50": 3, "dexter_c0": 4}
    jobs.sort(key=lambda job: (order[job["dataset"]], job["threshold"]))
    proposed = {"schema": 1, "jobs": jobs}
    if MANIFEST.exists() and load(MANIFEST) != proposed:
        raise RuntimeError("Existing manifest differs. Preserve this run and use a new experiment directory.")
    if not MANIFEST.exists():
        save(MANIFEST, proposed)
    return proposed


def pair_metrics(groups, gold):
    """Contingency form of the baseline pair-set micro precision, recall and F1."""
    seen = set()
    predicted = true_positive = 0
    for group in groups:
        if len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("Prediction is not a partition")
        seen.update(group)
        predicted += comb(len(group), 2)
        true_positive += sum(comb(count, 2) for count in Counter(gold[u] for u in group).values())
    if seen != set(gold):
        raise ValueError("Prediction omits records")
    gold_total = sum(comb(count, 2) for count in Counter(gold.values()).values())
    return {"tp": true_positive, "fp": predicted - true_positive, "fn": gold_total - true_positive,
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / gold_total if gold_total else 0.0,
            "f1": 2 * true_positive / (predicted + gold_total) if predicted + gold_total else 0.0}


def input_hash(directory):
    digest = hashlib.sha256()
    for path in sorted(x for x in directory.rglob("*") if x.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
    return digest.hexdigest() if directory.is_dir() else None


def run_job(job):
    started = perf_counter()
    path = RESULTS / f"{job['id']}.json"
    record = {**job, "status": "running", "pid": os.getpid(), "started_epoch": time()}
    save(path, record)

    def stage(name):
        save(path, {**record, "stage": name, "stage_epoch": time()})
        print(f"{job['id']} {name}", flush=True)

    try:
        import random
        import matplotlib
        matplotlib.use("Agg")
        import networkx as nx
        from graphCR.data.test_data import famer_constant, reader
        from impact_graphcr import Oracle, run_repair

        stage("verify_and_load")
        directory = ROOT / job["input_graph"]
        if input_hash(directory) != job["input_graph_checksum"]:
            raise RuntimeError(f"Input checksum mismatch for {directory}")
        random.seed(job["config"]["seed"])
        entities, graphs, baseline_clusters = reader.read_data(str(directory), 0.0)
        del baseline_clusters
        gold = {u: entity.properties[famer_constant.REC_ID] for u, entity in entities.items()}
        source_of = {u: entity.resource for u, entity in entities.items()}
        seen = {u for graph in graphs for u in graph}
        for graph in graphs:
            graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        for u in sorted(set(entities) - seen):
            graph = nx.Graph()
            graph.add_node(u)
            graphs.append(graph)
        graphs.sort(key=lambda graph: min(graph))
        print(f"Loaded {len(entities)} records and {sum(g.number_of_edges() for g in graphs)} edges",
              flush=True)
        record.update(records=len(entities), original_components=len(graphs),
                      observed_edges=sum(g.number_of_edges() for g in graphs))
        del entities
        load_seconds = perf_counter() - started
        oracle = Oracle(gold, job["config"]["labeling_budget"])
        clusters, research_stats = run_repair(graphs, source_of, oracle, job["config"], stage)
        stage("evaluate")
        evaluation_start = perf_counter()
        metrics = pair_metrics(clusters, gold)
        timing = research_stats["stage_seconds"]
        timing.update(load_and_checksum=load_seconds, evaluation=perf_counter() - evaluation_start)
        cut_audits = research_stats.pop("cut_audits")
        save(RESULTS / f"{job['id']}.artifacts.json",
             {"config_hash": job["config_hash"], "clusters": clusters,
              "oracle_answers": [[*key, value] for key, value in oracle.answers.items()],
              "cut_audits": cut_audits})
        record.update(metrics, **research_stats, labels_used=len(oracle.answers),
                      labels_by_phase=dict(oracle.counts), status="completed")
    except Exception as exc:
        record.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        print(record["traceback"], file=sys.stderr, flush=True)
    mem = psutil.Process().memory_info()
    record.update(runtime_seconds=perf_counter() - started, finished_epoch=time(),
                  peak_working_set_bytes=getattr(mem, "peak_wset", None))
    save(path, record)
    return record["status"] == "completed"


def previous_result(job):
    path = RESULTS / f"{job['id']}.json"
    if not path.exists():
        return None
    result = load(path)
    if result.get("config_hash") != job["config_hash"]:
        raise RuntimeError(f"Stale configuration in {path}")
    if result.get("status") == "completed":
        artifacts = load(RESULTS / f"{job['id']}.artifacts.json")
        if artifacts["config_hash"] != job["config_hash"]:
            raise RuntimeError(f"Stale artifacts for {job['id']}")
    return result


def worker_environment():
    env = dict(os.environ, PYTHONHASHSEED="0")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    return env


def campaign(jobs, retry_failed):
    LOGS.mkdir(parents=True, exist_ok=True)
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    # A kernel lock is released even if Windows terminates the coordinator.
    import msvcrt
    with (PROGRESS.parent / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        active = None
        completed, failed = {}, {}
        pending = []
        for job in jobs:
            result = previous_result(job)
            if result and result["status"] == "completed":
                completed[job["id"]] = result["runtime_seconds"]
            elif result and result["status"] == "failed" and not retry_failed:
                failed[job["id"]] = result.get("error")
            else:
                if result and result["status"] == "running" and psutil.pid_exists(result["pid"]):
                    worker = psutil.Process(result["pid"])
                    if (abs(worker.create_time() - result["started_epoch"]) < 60
                            and job["id"] in worker.cmdline()):
                        raise RuntimeError(f"Live orphan worker for {job['id']}")
                pending.append(job)

        def write_progress(status):
            save(PROGRESS, {"pid": os.getpid(), "status": status, "updated_epoch": time(),
                            "active": active, "completed_seconds": completed, "failed": failed,
                            "queued": [job["id"] for job in pending]})

        write_progress("running")
        while pending:
            job = pending[0]
            inputs = ROOT / job["input_graph"]
            reader_bytes = sum(path.stat().st_size for path in inputs.rglob("*")
                               if path.is_file() and "edges" in path.relative_to(inputs).as_posix())
            minimum = max(job["config"]["minimum_available_gib"] * 2**30,
                          1.25 * 2**30 + 20 * reader_bytes)
            if psutil.virtual_memory().available < minimum:
                write_progress("waiting_for_memory")
                sleep(15)
                continue
            pending.pop(0)
            with (LOGS / f"{job['id']}.log").open("a", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-u", str(Path(__file__)),
                                          "--worker", job["id"]], cwd=ROOT,
                                         stdout=stream, stderr=subprocess.STDOUT,
                                         env=worker_environment())
                active = {"id": job["id"], "pid": child.pid, "log": str(LOGS / f"{job['id']}.log")}
                write_progress("running")
                exit_code = child.wait()
            result = previous_result(job)
            if exit_code == 0 and result and result["status"] == "completed":
                completed[job["id"]] = result["runtime_seconds"]
            else:
                failed[job["id"]] = (result or {}).get("error", f"Worker exited {exit_code}")
                if not result or result["status"] == "running":
                    save(RESULTS / f"{job['id']}.json",
                         {**job, "status": "failed", "error": failed[job["id"]]})
            active = None
            write_progress("running")
        write_progress("completed_with_failures" if failed else "completed")
        return int(bool(failed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.worker:
        job = next(job for job in load(MANIFEST)["jobs"] if job["id"] == args.worker)
        if source_hash() != job["implementation_hash"]:
            raise RuntimeError("Method changed after manifest preparation")
        return int(not run_job(job))
    jobs = make_manifest()["jobs"]
    if args.prepare:
        print(f"Prepared {len(jobs)} jobs at {MANIFEST}")
        return 0
    if args.benchmark:
        # Two preregistered Phase A jobs bracket the input sizes and are reused.
        jobs = [jobs[0], next(job for job in jobs
                              if job["dataset"] == "dexter_c0" and job["threshold"] == 0.3)]
    return campaign(jobs, args.retry_failed)


if __name__ == "__main__":
    raise SystemExit(main())
