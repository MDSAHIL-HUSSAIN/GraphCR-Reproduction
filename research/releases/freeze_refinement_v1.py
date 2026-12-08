"""Build and verify the local, self-contained GraphCR refinement 1.0 snapshot."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from run_confirmation import (DEV, OUT, SEEDS, complete, digest, folders,
                              input_hash, load, manifest)

RELEASE = "GraphCR-Refinement-v1.0"
OUTPUT = Path(__file__).resolve().parent / RELEASE
CATALOG = "RELEASE_MANIFEST.json"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def verification():
    development = load(DEV / "manifest.json")
    confirmation = load(OUT / "manifest.json")
    progress = load(OUT / "progress.json")
    validation = load(ROOT / "research/reports/COMPLETE_SCIENTIFIC_VALIDATION.json")
    analysis = load(OUT / "confirmation_analysis.json")
    check(confirmation == manifest(), "Frozen confirmation source or environment differs")
    check(digest(DEV / "manifest.json") == validation["frozen_manifest_sha256"]
          and len(development) == 13, "Development manifest differs")
    check(progress["status"] == "completed" and not progress["failed"]
          and not progress["running"] and not progress["queued"] and analysis["completed"] == 39,
          "Confirmation is incomplete")
    audited = {row["id"]: row for row in validation["rows"]}
    confirmed_rows = {row["id"]: row for row in analysis["rows"]}
    names = {}
    for job in development:
        identifier = job["id"]
        check(job["config"]["seed"] == 31, f"Unexpected development seed in {identifier}")
        folder = ROOT / job["input_graph"]
        check(input_hash(folder) == job["input_graph_checksum"], f"Input differs: {folder}")
        row = audited[identifier]
        check(row["input_checksum"] == job["input_graph_checksum"]
              and row["config_hash"] == job["config_hash"]
              and all(digest(folder / path) == sha for path, sha in row["file_sha256"].items()),
              f"Development input provenance differs in {identifier}")
        result = DEV / "raw" / f"{identifier}.json"
        artifacts = DEV / "raw" / f"{identifier}.artifacts.json"
        scores, bundle = load(result), load(artifacts)
        check(scores["status"] == "completed"
              and scores["config_hash"] == bundle["config_hash"] == job["config_hash"]
              and len(bundle["queried_labels"]) == 2000
              and set(bundle["partitions"]) == {"graphcr", "single_model", "robust"},
              f"Development artifacts do not match {identifier}")
        for arm, score in scores["arms"].items():
            check(all(abs(score[key] - row["arms"][arm][key]) < 1e-14 for key in score),
                  f"Development results differ from independent audit for {identifier}")
        names[identifier] = {"seed": 31, "kind": "development",
                             "result": result.relative_to(ROOT).as_posix(),
                             "partitions_ledger_and_decisions": artifacts.relative_to(ROOT).as_posix()}
    jobs = confirmation["jobs"]
    check(Counter(j["config"]["seed"] for j in jobs) == dict.fromkeys(SEEDS, 13)
          and set(progress["completed"]) == {j["id"] for j in jobs}, "Confirmation coverage differs")
    for job in jobs:
        identifier = job["id"]
        check(complete(job), f"Invalid confirmation result: {identifier}")
        cache, result = folders(job)
        audit = load(result / "audit.json")
        check(audit["oracle"]["unique"] == 2000 and audit["oracle"]["additional_refinement_queries"] == 0
              and audit["arms"] == confirmed_rows[identifier]["arms"]
              and (cache / "classifier.joblib").is_file(), f"Missing model or audit for {identifier}")
        names[identifier] = {"seed": job["config"]["seed"], "kind": "confirmation",
                             "result": result.relative_to(ROOT).as_posix(),
                             "checkpoint": cache.relative_to(ROOT).as_posix(),
                             "model": (cache / "classifier.joblib").relative_to(ROOT).as_posix()}
    check(len(names) == 52, "Expected 52 distinct paired results")
    return development, confirmation, names


def source_files(development):
    paths = [
        "research/configs", "research/tests", "research/reports", "research/refinement_runs",
        "research/confirmation_runs", "research/results/REFERENCE_EXTRACTION.md",
        "vendor/graphCR", "original_source/graphCR", "paper/graphCR.pdf",
        "configs/experiment_manifest.yaml", "scripts/generate_manifest.py", "scripts/prepare_wdc.py",
        "checkpoints/wdc_active_learning_trace.json", "data/raw/DEXTER",
        "data/raw/ALMSER/benchmark_tasks/lspc_computers", "requirements-local-original.txt",
        "environment/local_original_environment.json", "environment/setup_local_original.ps1",
        "results/benchmarks/local_worker_benchmark.json",
        "results/local/shards/cfg-e481ee665a77d041.json",
        *(j["input_graph"] for j in development),
    ]
    paths.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / "research").iterdir()
                 if p.is_file() and p.suffix in (".py", ".ps1", ".md"))
    selected = set()
    for name in paths:
        path = ROOT / name
        check(path.exists(), f"Release input missing: {name}")
        for file in path.rglob("*") if path.is_dir() else [path]:
            relative = file.relative_to(ROOT)
            if (file.is_file() and not {".git", "__pycache__", ".pytest_cache"}.intersection(relative.parts)
                    and not file.name.endswith((".pyc", ".lock.tmp", ".partial"))):
                selected.add(relative.as_posix())
    return sorted(selected)


def readme():
    return """# GraphCR-anchored probabilistic partition refinement Version 1.0

This release preserves the exact tested implementation and configuration, the
13 development runs at seed 31, and the 39 fresh confirmation runs at seeds
41, 59 and 71. The version name applies to the archive. The internal
development-era config version string and source bytes were preserved so that
all recorded hashes still resolve to the tested files.

All 39 confirmation bundles include their original trained classifier,
learning checkpoint, ordered graph features and predictions, oracle trace,
candidate banks, simulated truth indices, scored candidates, final clusters,
and audit. Seed 31 retains its original memberships, queried labels, decision
logs, metrics, and execution logs. No saved seed-31 classifiers or complete
learning intermediates existed to include.

See research/reports/COMPLETE_SCIENTIFIC_VALIDATION.md for development and
research/confirmation_runs/confirmation_analysis.md for confirmation. WDC is a
fixed-input reconstruction with 1,000 upstream training labels plus the shared
2,000 unique downstream label cap.

RELEASE_MANIFEST.json records SHA-256 per file, all paired-job locations,
frozen scientific source and configuration hashes, and installed package
versions. Verify the external archive digest before extracting. Run Python
3.10 in a matching Windows environment to consume trusted archived joblib
files. The archive contains the inputs and Python dependency records without
bundling an installed virtual environment.
"""


def verify_archive(path, expected_archive_digest=None):
    if expected_archive_digest:
        check(digest(path).lower() == expected_archive_digest.lower(), "Archive digest mismatch")
    with ZipFile(path) as archive:
        catalog = json.loads(archive.read(CATALOG))
        names = archive.namelist()
        members = catalog["files"]
        check(len(names) == len(set(names)) and set(names) == members.keys() | {CATALOG},
              "Archive entry list differs from manifest")
        for name, info in members.items():
            with archive.open(name) as stream:
                sha = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            check(archive.getinfo(name).file_size == info["bytes"]
                  and sha.hexdigest() == info["sha256"], f"Archived file does not match {name}")
    return catalog


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / f"{RELEASE}.zip"
    sidecar = OUTPUT / "SHA256SUMS.txt"
    check(not archive.exists(), f"Release already exists: {archive}. Use --verify to check it.")
    staging = OUTPUT / f".{RELEASE}.{os.getpid()}.tmp"
    development, confirmation, jobs = verification()
    files = source_files(development)
    text = readme()
    catalog = {"release": RELEASE, "frozen_utc": datetime.now(timezone.utc).isoformat(),
               "scientific_source": confirmation["source"],
               "instrumentation": confirmation["instrumentation"],
               "partition_refinement_config_sha256": confirmation["frozen_config_sha256"],
               "development_campaign_manifest_sha256": confirmation["development_manifest_sha256"],
               "confirmation_campaign_manifest_sha256": digest(OUT / "manifest.json"),
               "benchmark_graphs": {j["input_graph"]: j["input_graph_checksum"] for j in development},
               "development_seed": 31, "confirmation_seeds": list(SEEDS), "jobs": jobs,
               "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                           "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions()))},
               "files": {name: {"bytes": (ROOT / name).stat().st_size, "sha256": digest(ROOT / name)}
                         for name in files}}
    content = text.encode("utf-8")
    catalog["files"]["RELEASE_README.md"] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    new_manifest = json.dumps(catalog, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            for name in files:
                bundle.write(ROOT / name, name)
            bundle.writestr("RELEASE_README.md", content)
            bundle.writestr(CATALOG, new_manifest)
        verify_archive(staging)
        sha = digest(staging)
        (OUTPUT / CATALOG).write_text(new_manifest, encoding="utf-8", newline="\n")
        (OUTPUT / "RELEASE_README.md").write_bytes(content)
        staging.rename(archive)
        sidecar.write_text(f"{sha}  {archive.name}\n", encoding="ascii")
        archive.chmod(0o444)
    finally:
        if staging.exists():
            staging.unlink()
    print(f"Verified {len(jobs)} paired jobs and {len(catalog['files'])} archive members: {archive}")
    print(f"Archive SHA-256: {sha}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        sha = (OUTPUT / "SHA256SUMS.txt").read_text(encoding="ascii").split()[0]
        verified = verify_archive(OUTPUT / f"{RELEASE}.zip", sha)
        print(f"Verified {len(verified['jobs'])} paired jobs and {len(verified['files'])} archive members.")
    elif not sys.argv[1:]:
        build()
    else:
        raise SystemExit("Usage: freeze_refinement_v1.py [--verify]")
