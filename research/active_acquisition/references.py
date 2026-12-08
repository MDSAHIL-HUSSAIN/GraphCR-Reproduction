"""Build a portable CPAL manifest from the checksum-verified V1 release."""
import argparse
import gzip
from pathlib import Path
import json

from experiment import HERE, ROOT, load, plan, save, specification
from run_confirmation import digest, load_gzip

RELEASE = ROOT/"research/releases/GraphCR-Refinement-v1.0/RELEASE_MANIFEST.json"
DEV = ROOT/"research/refinement_runs"
CONFIRM = ROOT/"research/confirmation_runs"
SEEDS = (31, 41, 59, 71)


def registered(path, release):
    sha = release["files"][path.relative_to(ROOT).as_posix()]["sha256"]
    if digest(path) != sha:
        raise ValueError(f"Frozen release checksum mismatch: {path.name}")
    return sha


def build(destination):
    release = load(RELEASE)
    development = load(DEV/"manifest.json")
    confirmation = load(CONFIRM/"manifest.json")
    for path, key in [(DEV/"manifest.json", "development_campaign_manifest_sha256"),
                      (CONFIRM/"manifest.json", "confirmation_campaign_manifest_sha256")]:
        if digest(path) != release[key]:
            raise ValueError(f"Invalid frozen campaign manifest: {path}")
    current = {j["id"]:j for j in plan()}
    if len(current) != 13:
        raise ValueError("Invalid development graph coverage")
    portable = []
    settings = ("dataset", "threshold", "input_graph", "input_graph_checksum", "initial_training_size",
                "iteration_budget", "bootstrap_classifier_count", "selection_strategy", "noise_ratio",
                "graph_features", "edge_features", "oracle_type", "code")
    for original in [*development, *confirmation["jobs"]]:
        seed = original["config"]["seed"]
        name = original["id"]
        base = current[name.rsplit("_", 1)[0]+"_31"]
        job = specification(base, seed)
        if (any(job[k] != original[k] for k in settings) or job["config"] != original["config"]
                or job["software"] != original["software"] or seed not in SEEDS
                or release["benchmark_graphs"][job["input_graph"]] != job["input_graph_checksum"]):
            raise ValueError(f"Incompatible frozen settings: {name}")
        folder = destination/name
        folder.mkdir(parents=True, exist_ok=True)
        if seed == 31:
            metrics = DEV/"raw"/f"{name}.json"
            oracle = DEV/"raw"/f"{name}.artifacts.json"
            provenance = {"metrics":registered(metrics, release), "oracle_and_partition":registered(oracle, release)}
            evidence = load(oracle)
            ledger = evidence["queried_labels"]
            warm = None  # Seed 31 stores the ordered ledger, without phase annotations.
            score = load(metrics)
            expected = score["config_hash"]
            if evidence["config_hash"] != expected:
                raise ValueError(f"Seed-31 cache misalignment: {name}")
            arms = score["arms"]
            timings = {"full":score["runtime_seconds"]}
            features = None
        else:
            cache = CONFIRM/"checkpoints"/original["learning_cache_key"]
            metrics = CONFIRM/"results"/name/"audit.json"
            oracle = cache/"oracle.json.gz"
            captured = cache/"graph_and_learning.jsonl.gz"
            provenance = {key:registered(path, release) for key, path in
                          (("metrics", metrics), ("oracle", oracle), ("feature_capture", captured))}
            evidence = load_gzip(oracle)
            ledger = evidence["unique_answers"]
            warm = [list(sorted((u, v)))+[y] for phase, u, v, y, duplicate in evidence["calls"]
                    if phase in ("initial", "fallback_probe") and not duplicate]
            score = load(metrics)
            expected = score["config_hash"]
            arms = score["arms"]
            features_path = folder/"filtered.jsonl.gz"
            with gzip.open(captured, "rt", encoding="utf-8") as source, \
                    gzip.GzipFile(filename=features_path, mode="wb", compresslevel=3, mtime=0) as target:
                for line in source:
                    if json.loads(line)["kind"] == "filtered_component":
                        target.write(line.encode())
            features = digest(features_path)
            learning_path = cache/"learning.json"
            provenance["learning"] = registered(learning_path, release)
            timings = load(learning_path)["stage_seconds_excluding_capture_io"]
        if (expected != original["config_hash"] or len(ledger) != 2000
                or len({tuple(pair[:2]) for pair in ledger}) != 2000
                or (warm is not None and (not warm or ledger[:len(warm)] != warm))):
            raise ValueError(f"Incompatible baseline ledger: {name}")
        entry = dict(id=name, job=job, baseline_config_hash=expected, source=provenance,
                     cached_features_sha256=features, arms={a: arms[a] for a in ("graphcr", "robust")},
                     historical_seconds=timings, ledger=ledger, warm=warm)
        save(folder/"baseline.json", entry)
        portable.append({"id":name, "dataset":job["dataset"], "seed":seed,
                         "baseline_sha256":digest(folder/"baseline.json")})
    if len(portable) != 52 or len({j["id"] for j in portable}) != 52:
        raise ValueError("Incomplete frozen campaign")
    sources = {p.name:digest(p) for p in HERE.glob("*.py") if not p.name.startswith("test_")}
    save(destination/"manifest.json", dict(sources=sources, jobs=portable,
                                            release_sha256=digest(RELEASE)))
    print(f"Verified {len(portable)} frozen baseline pairs and prepared {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)

