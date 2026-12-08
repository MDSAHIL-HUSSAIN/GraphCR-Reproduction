from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "graphCR"))
from graphCR.baselines.louvian_error_detection import classifiy_edges  # noqa: E402
from graphCR.data.test_data import reader  # noqa: E402
from graphCR.evaluation.quality import metrics  # noqa: E402


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--manifest", default="configs/experiment_manifest_audited.yaml")
    parser.add_argument("--output-dir", default="results/cloud/shards")
    args = parser.parse_args()
    manifest = yaml.safe_load((ROOT / args.manifest).read_text(encoding="utf-8"))
    experiment = next(row for row in manifest["experiments"] if row["experiment_id"] == args.experiment_id)
    method = experiment.get("baseline_method")
    if method not in {"err_louvain", "err_louvain_sim"}:
        raise SystemExit(f"Unsupported official baseline: {method}")
    started = time.time()
    record = {
        **experiment,
        "execution_status": "running",
        "execution_started_utc": started,
        "execution_hardware": {"hostname": socket.gethostname(), "platform": platform.platform(),
                               "logical_cpu_count": os.cpu_count(), "python": sys.version},
        "execution_environment": {"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        "execution_implementation_hash": file_hash(
            ROOT / "vendor" / "graphCR" / "graphCR" / "baselines" / "louvian_error_detection.py"
        ),
        "official_method_parameters": {
            "error_threshold": 0.2 if method == "err_louvain" else 0.3,
            "weight_label": "weight" if method == "err_louvain" else "sim",
            "source": "GraphCR public repository baseline module; thresholds from paper Section 5.5",
        },
    }
    destination = ROOT / args.output_dir / f"{experiment['experiment_id']}.json"
    atomic_json(destination, record)
    try:
        entities, graphs, clusters = reader.read_data(str(ROOT / experiment["input_graph"]), 0.0)
        repaired = []
        error_threshold = record["official_method_parameters"]["error_threshold"]
        weight_label = record["official_method_parameters"]["weight_label"]
        for graph, cluster in zip(graphs, clusters):
            _, _, _, cleaned = classifiy_edges(
                graph.copy(), cluster, error_threshold=error_threshold,
                weight_label=weight_label, seed=int(experiment["seed"]),
            )
            repaired.extend(cleaned)
        gold = reader.generate_gold_clusters(entities)
        num_pred, num_gold, tp, precision, recall, f1 = metrics.compute_quality(repaired, gold)
        record.update({
            "execution_status": "completed", "predicted_links": num_pred, "gold_links": num_gold,
            "tp": tp, "fp": num_pred - tp, "fn": num_gold - tp,
            "precision": precision, "recall": recall, "f1": f1,
            "repaired_cluster_count": len(repaired),
        })
    except Exception as exc:
        record.update({"execution_status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
    record["execution_finished_utc"] = time.time()
    record["elapsed_seconds"] = record["execution_finished_utc"] - started
    atomic_json(destination, record)
    print(json.dumps({"experiment_id": args.experiment_id, "status": record["execution_status"],
                      "elapsed_seconds": record["elapsed_seconds"]}))
    if record["execution_status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
