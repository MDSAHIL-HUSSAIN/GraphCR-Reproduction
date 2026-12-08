from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_all import run_graphcr  # noqa: E402


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*.py")):
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(child.read_bytes())
    return digest.hexdigest()


def hardware_report() -> dict:
    cpu = platform.processor()
    commands = (
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        if os.name == "nt"
        else ["sh", "-c", "lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1"]
    )
    try:
        cpu = subprocess.check_output(commands, text=True, timeout=15).strip() or cpu
    except Exception:
        pass
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
    }


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs/experiment_manifest_audited.yaml")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-dir", default="results/local/shards")
    parser.add_argument("--artifact-dir", default="results/local/legacy")
    parser.add_argument("--allow-completed", action="store_true")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    experiment = next((item for item in manifest["experiments"] if item["experiment_id"] == args.experiment_id), None)
    if experiment is None:
        raise SystemExit(f"Unknown experiment ID: {args.experiment_id}")
    if experiment["status"] != "pending" and not args.allow_completed:
        raise SystemExit(f"Experiment is not pending: {experiment['status']}")
    if experiment.get("baseline_method") != "graphcr":
        raise SystemExit(f"Unsupported local method: {experiment.get('baseline_method')}")

    started = time.time()
    record = {
        **experiment,
        "execution_status": "running",
        "execution_started_utc": started,
        "execution_hardware": hardware_report(),
        "execution_environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "GRAPHCR_INNER_JOBS": os.environ.get("GRAPHCR_INNER_JOBS"),
            "GRAPHCR_COSINE_BLOCK_ROWS": os.environ.get("GRAPHCR_COSINE_BLOCK_ROWS"),
        },
        "execution_implementation_hash": tree_hash(ROOT / "vendor" / "graphCR"),
    }
    destination = ROOT / args.output_dir / f"{experiment['experiment_id']}.json"
    atomic_json(destination, record)
    try:
        result = run_graphcr(experiment, smoke=False, artifact_dir=ROOT / args.artifact_dir)
        if "dataset" in result:
            result["implementation_dataset_label"] = result.pop("dataset")
        record.update(result)
        record["execution_status"] = "completed"
    except Exception as exc:
        record.update({"execution_status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
    record["execution_finished_utc"] = time.time()
    record["elapsed_seconds"] = record["execution_finished_utc"] - started
    atomic_json(destination, record)
    print(json.dumps({"experiment_id": experiment["experiment_id"], "status": record["execution_status"], "output": str(destination), "elapsed_seconds": record["elapsed_seconds"]}))
    if record["execution_status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
