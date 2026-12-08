"""Recheck immutable Phase A artifacts against source data and write analysis outputs."""

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from run_experiments import HERE, ROOT, MANIFEST, RESULTS, input_hash, load, save

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from graphCR.data.test_data import famer_constant, reader


def require(condition, message):
    if not condition:
        raise ValueError(message)


def counts(groups, gold):
    predicted = true_positive = 0
    worst = (0, 0, 0, None)
    largest = 0
    for members in groups:
        group_tp = sum(math.comb(n, 2) for n in Counter(gold[u] for u in members).values())
        n = len(members)
        largest = max(largest, n)
        group_pairs = math.comb(n, 2)
        predicted += group_pairs
        true_positive += group_tp
        if group_pairs - group_tp > worst[0]:
            worst = (group_pairs - group_tp, n, group_tp, min(members))
    gold_total = sum(math.comb(n, 2) for n in Counter(gold.values()).values())
    return dict(tp=true_positive, fp=predicted - true_positive, fn=gold_total - true_positive,
                precision=true_positive / predicted if predicted else 0.0,
                recall=true_positive / gold_total if gold_total else 0.0,
                f1=2 * true_positive / (predicted + gold_total) if predicted + gold_total else 0.0,
                largest_cluster=largest, worst_cluster_fp=worst[0], worst_cluster_records=worst[1],
                worst_cluster_tp=worst[2], worst_cluster_anchor=worst[3])


def core_groups(graphs, resources):
    """Reconstruct the initial source-top partition without training a model."""
    for graph in graphs:
        maxima = {}
        for u, neighbors in graph.adj.items():
            top = {}
            for v, data in neighbors.items():
                source = resources[v]
                top[source] = max(top.get(source, -math.inf), data["sim"])
            maxima[u] = top
        core = nx.subgraph_view(graph, filter_edge=lambda u, v: (
            graph[u][v]["sim"] == maxima[u][resources[v]]
            or graph[u][v]["sim"] == maxima[v][resources[u]]))
        yield from nx.connected_components(core)


def check_job(job, published, baseline):
    result = load(RESULTS / f"{job['id']}.json")
    artifacts = load(RESULTS / f"{job['id']}.artifacts.json")
    require(result["status"] == "completed", "Result did not complete")
    for key, expected in job.items():
        require(result[key] == expected, f"Manifest mismatch for {key}")
    require(artifacts["config_hash"] == job["config_hash"], "Artifact hash mismatch")
    directory = ROOT / job["input_graph"]
    require(input_hash(directory) == job["input_graph_checksum"], "Input checksum changed")
    random.seed(job["config"]["seed"])
    entities, graphs, original_clusters = reader.read_data(str(directory), 0.0)
    del original_clusters
    gold = {u: entity.properties[famer_constant.REC_ID] for u, entity in entities.items()}
    source = {u: entity.resource for u, entity in entities.items()}
    del entities
    component_of = {u: i for i, graph in enumerate(graphs) for u in graph}
    for u in sorted(set(gold) - set(component_of)):
        component_of[u] = len(graphs)
        graphs.append(nx.empty_graph([u]))
    for graph in graphs:
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    require(len(gold) == result["records"], "Incorrect result record count")
    require(len(graphs) == result["original_components"], "Incorrect component count")
    require(sum(graph.number_of_edges() for graph in graphs) == result["observed_edges"],
            "Incorrect observed edge count")
    seen = set()
    for cluster in artifacts["clusters"]:
        require(bool(cluster), "Empty output cluster")
        i = component_of[cluster[0]]
        for u in cluster:
            require(u not in seen, f"Duplicate record {u}")
            require(component_of[u] == i, f"Cross-component output pair involving {u}")
            seen.add(u)
    require(seen == gold.keys(), "Missing records")
    asked = set()
    missing_queries = 0
    for u, v, answer in artifacts["oracle_answers"]:
        key = tuple(sorted((u, v)))
        require(u != v and key not in asked, "Duplicate or self oracle question")
        require(component_of[u] == component_of[v], "Question outside candidate population")
        require(answer == int(gold[u] == gold[v]), "Incorrect oracle answer")
        missing_queries += not graphs[component_of[u]].has_edge(u, v)
        asked.add(key)
    require(len(asked) == result["labels_used"] == sum(result["labels_by_phase"].values())
            and len(asked) <= job["config"]["labeling_budget"], "Oracle ledger mismatch")
    metrics = counts(artifacts["clusters"], gold)
    original = counts(graphs, gold)
    core = counts(core_groups(graphs, source), gold)
    for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
        require(math.isclose(metrics[key], result[key], rel_tol=1e-12), f"Incorrect {key}")
    delta = metrics["f1"] - float(published["published_f1"])
    tolerance = float(published["approx_f1_uncertainty"])
    assessment = "above" if delta > tolerance else "below" if delta < -tolerance else "within"
    return {
        "dataset": job["dataset"], "threshold": job["threshold"], "seed": job["config"]["seed"],
        "published_f1": float(published["published_f1"]), "published_f1_tolerance": tolerance,
        "published_comparison": assessment, **metrics, "absolute_f1_delta": delta,
        "relative_f1_change_pct": 100 * delta / float(published["published_f1"]),
        "reproduced_f1": baseline["f1"] if baseline else None,
        "reproduced_shard": baseline["path"] if baseline else None,
        "runtime_seconds": result["runtime_seconds"],
        "peak_working_set_bytes": result["peak_working_set_bytes"],
        "labels": len(asked), "missing_pair_queries": missing_queries,
        "missing_pair_prior": result["missing_pair_prior"],
        "first_merge_boundary": result["repair_sweeps"][0]["boundary"],
        "original_f1": original["f1"], "core_f1": core["f1"],
        "original_largest_cluster": original["largest_cluster"],
        "core_largest_cluster": core["largest_cluster"],
        "core_worst_cluster_fp": core["worst_cluster_fp"],
        "core_fp": core["fp"], "core_fn": core["fn"],
        "component_local_recall_ceiling": original["recall"],
        "records": len(gold),
    }


def available_baselines(jobs):
    """Use only already-present and manifest-matched seed-31 f01 baseline shards."""
    import yaml
    from scripts.generate_manifest import BEST_STRATEGY
    eligible = {(job["dataset"], job["threshold"]): job for job in jobs}
    canonical = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml")
                               .read_text(encoding="utf-8"))
    rows = {row["experiment_id"]: row for row in canonical["experiments"]
            if row.get("baseline_method") == "graphcr" and row.get("labeling_budget") == 2000
            and row.get("seed") == 31 and row.get("oracle_type") == "perfect"
            and row.get("noise_ratio") == 0 and row.get("feature_combination") == "f01"
            and row.get("selection_strategy") == BEST_STRATEGY.get(row.get("dataset"))}
    matches = {}
    for campaign in ("local", "cloud"):
        directory = ROOT / "results" / campaign / "shards"
        for path in sorted(directory.glob("*.json")):
            row = rows.get(path.stem)
            if not row:
                continue
            record = load(path)
            key = (row["dataset"], row["threshold"])
            if key not in eligible or key in matches:
                continue
            job = eligible[key]
            if (record.get("execution_status") == "completed"
                    and record.get("canonical_hash") == row["canonical_hash"]
                    and job["input_graph_checksum"] == record.get("input_graph_checksum")
                    and "f1" in record):
                matches[key] = {**record, "path": path.relative_to(ROOT).as_posix()}
    return matches


def plot(rows, destination):
    labels = [f"{row['dataset'].replace('dexter_', 'Dexter ').replace('musicbrainz', 'MusicBrainz').replace('wdc', 'WDC')}"
              f"  {row['threshold'] if row['threshold'] != -1 else '(original)'}" for row in rows]
    x = range(len(rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 6), sharey=True,
                               gridspec_kw={"width_ratios": [1.2, 1]})
    a.errorbar([r["published_f1"] for r in rows], x,
               xerr=[r["published_f1_tolerance"] for r in rows], fmt="s", ms=5,
               color="#56616b", label="Published GraphCR (digitized)")
    a.scatter([r["f1"] for r in rows], x, s=35, color="#005d89", label="Impact GraphCR")
    for i, row in enumerate(rows):
        a.plot([row["f1"], row["published_f1"]], [i, i], color="0.78", zorder=1)
    b.scatter([r["precision"] for r in rows], x, s=35, color="#005d89", label="Precision")
    b.scatter([r["recall"] for r in rows], x, s=35, marker="D", color="#a34b00", label="Recall")
    a.set_yticks(list(x), labels)
    a.invert_yaxis()
    for axis, label in ((a, "Pairwise micro-F1"), (b, "Impact GraphCR score")):
        axis.set(xlim=(0, 1.02), xlabel=label)
        axis.grid(axis="x", alpha=.2)
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    jobs = load(MANIFEST)["jobs"]
    with (HERE / "results" / "published_graphcr_reference.csv").open(newline="") as stream:
        published = {(r["dataset"], float(r["threshold"])): r for r in csv.DictReader(stream)}
    baselines = available_baselines(jobs)
    rows = []
    for job in jobs:
        key = (job["dataset"], job["threshold"])
        try:
            row = check_job(job, published[key], baselines.get(key))
        except Exception as exc:
            raise RuntimeError(f"Validation failed for {job['id']}") from exc
        rows.append(row)
        print(f"Validated {job['id']}, F1={row['f1']:.5f}", flush=True)
    rows.sort(key=lambda r: (r["dataset"].replace("dexter_c100", "dexter_c99"), r["threshold"]))
    out = HERE / "results" / "comparisons"
    details = {
        "validated_jobs": len(rows),
        "stock_vs_reference": dict(Counter(r["published_comparison"] for r in rows)),
        "mean_f1": mean(r["f1"] for r in rows),
        "mean_published_f1": mean(r["published_f1"] for r in rows),
        "mean_f1_delta": mean(r["absolute_f1_delta"] for r in rows),
        "mean_f1_delta_without_musicbrainz_035": mean(r["absolute_f1_delta"] for r in rows
            if (r["dataset"], r["threshold"]) != ("musicbrainz", .35)),
        "rows": rows,
    }
    save(out / "initial_validation.json", details)
    with (out / "initial_evaluation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, HERE / "results" / "figures" / "initial_f1_precision_recall.png")
    print(json.dumps({k: v for k, v in details.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
