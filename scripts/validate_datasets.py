from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "graphCR"))
from graphCR.data.test_data import reader  # noqa: E402
from graphCR.evaluation.quality import metrics  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def graph_stats(path: Path, dataset: str, threshold: float) -> dict:
    entities, graphs, clusters = reader.read_data(str(path), 0.0)
    gold = reader.generate_gold_clusters(entities)
    gold_links = metrics.generate_links(gold)
    input_links = {tuple(sorted(edge)) for graph in graphs for edge in graph.edges()}
    num_pred, num_gold, tp, precision, recall, f1 = metrics.compute_quality_with_edge_sets(input_links, gold_links)
    sims = [data["sim"] for graph in graphs for _, _, data in graph.edges(data=True)]
    sources = Counter(entity.resource for entity in entities.values())
    files = sorted(path.glob("*"))
    return {
        "dataset": dataset, "threshold": threshold, "path": path.relative_to(ROOT).as_posix(),
        "files": {f.name: sha256(f) for f in files if f.is_file()}, "records": len(entities),
        "data_sources": len(sources), "vertices": sum(g.number_of_nodes() for g in graphs),
        "edges": sum(g.number_of_edges() for g in graphs), "connected_components": len(graphs),
        "avg_component_size": sum(g.number_of_nodes() for g in graphs) / len(graphs),
        "avg_edges_per_component": sum(g.number_of_edges() for g in graphs) / len(graphs),
        "ground_truth_matches": num_gold, "initial_tp": tp, "initial_fp": num_pred - tp,
        "initial_fn": num_gold - tp, "initial_precision": precision, "initial_recall": recall,
        "initial_f1": f1, "similarity_min": min(sims), "similarity_mean": sum(sims) / len(sims),
        "similarity_max": max(sims), "duplicate_source_counts": dict(sources),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(encoding="utf-8"))
    seen = set()
    configs = []
    for exp in manifest["experiments"]:
        if not exp.get("input_graph"):
            continue
        key = (exp["dataset"], exp["threshold"], exp["input_graph"])
        if key not in seen:
            seen.add(key); configs.append(key)
    results = []
    for dataset, threshold, rel in configs[: args.limit or None]:
        path = ROOT / rel
        if not path.exists():
            results.append({"dataset": dataset, "threshold": threshold, "path": rel, "status": "missing"})
            continue
        row = graph_stats(path, dataset, threshold); row["status"] = "verified"; results.append(row)
    out_json = ROOT / "results" / "tables" / "initial_graph_metrics.json"
    out_csv = ROOT / "results" / "tables" / "initial_graph_metrics.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    fields = sorted({key for row in results for key in row if key not in {"files", "duplicate_source_counts"}})
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in results: writer.writerow({k: row.get(k) for k in fields})
    print(json.dumps({"verified": sum(r.get("status") == "verified" for r in results), "missing": sum(r.get("status") == "missing" for r in results), "output": str(out_json)}, indent=2))


if __name__ == "__main__":
    main()
