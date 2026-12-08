from __future__ import annotations

import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [31, 41, 59]
BUDGETS = [1000, 1500, 2000]
NOISE = [0.0, 0.1, 0.2, 0.5]

GRAPHS = [
    ("dexter_c0", 0.3, "data/graphs/DS-C0/DS-C0/SW_0.3"),
    ("dexter_c0", 0.5, "data/graphs/DS-C0/DS-C0/SW_0.5"),
    ("dexter_c0", 0.7, "data/graphs/DS-C0/DS-C0/SW_0.7"),
    ("dexter_c50", 0.3, "data/graphs/DS-C50/DS-C50/SW_0.3"),
    ("dexter_c50", 0.5, "data/graphs/DS-C50/DS-C50/SW_0.5"),
    ("dexter_c50", 0.7, "data/graphs/DS-C50/DS-C50/SW_0.7"),
    ("dexter_c100", 0.3, "data/graphs/DS-C100/DS-C100/SW_0.3"),
    ("dexter_c100", 0.5, "data/graphs/DS-C100/DS-C100/SW_0.5"),
    ("dexter_c100", 0.7, "data/graphs/DS-C100/DS-C100/SW_0.7"),
    ("musicbrainz", 0.35, "data/graphs/DS2-MusicBrainz/threshold_0.35"),
    ("musicbrainz", 0.40, "data/graphs/DS2-MusicBrainz/threshold_0.40"),
    ("musicbrainz", 0.45, "data/graphs/DS2-MusicBrainz/threshold_0.45"),
    ("wdc", -1, "data/graphs/DS-WDC/threshold_-1"),
]

FEATURES = {
    "f01": {"ids": "0/1/2/3/4/5/6/7/8/9", "node": ["pagerank", "closeness", "betweenness", "cluster_coefficient"], "edge": ["bridges", "betweenness", "complete_ratio"], "status": "verified"},
    "f02": {"ids": "0/1/2/3/4/5/6/7/8/9/10", "node": ["pagerank", "closeness", "betweenness", "cluster_coefficient", "degree"], "edge": ["bridges", "betweenness", "complete_ratio"], "status": "verified"},
    "f03": {"ids": "0/1/4/5/6/7/8/9", "node": ["pagerank", "closeness"], "edge": ["bridges", "betweenness", "complete_ratio"], "status": "verified"},
    "f04": {"ids": "4/5/6", "node": [], "edge": [], "status": "verified"},
    "f05": {"ids": None, "node": None, "edge": None, "status": "blocked_missing_methodology"},
    "f06": {"ids": None, "node": None, "edge": None, "status": "blocked_missing_methodology"},
    "f07": {"ids": None, "node": None, "edge": None, "status": "blocked_missing_methodology"},
    "f08": {"ids": None, "node": None, "edge": None, "status": "blocked_missing_methodology"},
}

BEST_STRATEGY = {"dexter_c0": "bootstrap_comb", "dexter_c50": "bootstrap_comb", "dexter_c100": "bootstrap", "musicbrainz": "bootstrap", "wdc": "bootstrap"}
BASELINES = ["clip", "mscd_ap", "mscd_slink", "mscd_clink", "mscd_alink", "err_louvain", "err_louvain_sim", "graphcr_1000", "graphcr_1500", "graphcr_2000"]


@lru_cache(maxsize=None)
def checksum(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def make_id(group: str, *parts: object) -> str:
    clean = [str(x).replace(".", "p").replace("/", "-") for x in parts]
    return "-".join([group.lower(), *clean])


def add(rows: list[dict], group: str, paper: str, dataset: str, threshold: float, path: str, **kwargs: object) -> None:
    key = [dataset, threshold, kwargs.get("feature_combination", "na"), kwargs.get("selection_strategy", "na"), kwargs.get("labeling_budget", "na"), kwargs.get("noise_ratio", 0), kwargs.get("baseline_method", "graphcr"), kwargs.get("seed", "na")]
    row = {
        "experiment_id": make_id(group, *key), "group": group, "paper_section": paper,
        "dataset": dataset, "threshold": threshold, "input_graph": path,
        "input_graph_checksum": checksum(ROOT / path), "initial_training_size": 20,
        "iteration_budget": 20, "bootstrap_classifier_count": 100,
        "oracle_type": "perfect", "repetition": None, "status": "pending",
        "expected_output_artifacts": [f"results/raw/{group.lower()}.jsonl"],
        "execution_dependencies": ["dataset_verified"],
    }
    row.update(kwargs)
    row["repetition"] = SEEDS.index(row["seed"]) + 1 if row.get("seed") in SEEDS else None
    if dataset == "wdc" and not (ROOT / path).exists():
        row["status"] = "blocked_wdc_graph_preparation"
        row["execution_dependencies"].append("wdc_graph_prepared")
    config = {k: row[k] for k in sorted(row) if k not in {"status", "configuration_hash"}}
    row["configuration_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    rows.append(row)


def build() -> dict:
    rows: list[dict] = []
    for ds, threshold, path in GRAPHS:
        add(rows, "E01", "5.1 / Tables 2,3,5 / Appendix A", ds, threshold, path, seed=None, baseline_method="input_graph", labeling_budget=0, noise_ratio=0.0)
    for (ds, threshold, path), (fid, feature), budget, seed in itertools.product(GRAPHS, FEATURES.items(), BUDGETS, SEEDS):
        add(rows, "E02", "5.2 / Figure 4", ds, threshold, path, seed=seed, feature_combination=fid, feature_ids=feature["ids"], graph_features=feature["node"], edge_features=feature["edge"], selection_strategy="bootstrap", labeling_budget=budget, noise_ratio=0.0, baseline_method="graphcr")
        if feature["status"] != "verified":
            rows[-1]["status"] = feature["status"]
    for (ds, threshold, path), budget, strategy, seed in itertools.product(GRAPHS, BUDGETS, ["bootstrap", "bootstrap_comb"], SEEDS):
        add(rows, "E03", "5.3 / Figure 5", ds, threshold, path, seed=seed, feature_combination="f01", graph_features=FEATURES["f01"]["node"], edge_features=FEATURES["f01"]["edge"], selection_strategy=strategy, labeling_budget=budget, noise_ratio=0.0, baseline_method="graphcr")
    for threshold, seed in itertools.product([0.3, 0.5, 0.7], SEEDS):
        path = f"data/graphs/DS-C0/DS-C0/SW_{threshold}"
        add(rows, "E04T4", "5.4 / Table 4", "dexter_c0", threshold, path, seed=seed, feature_combination="f01", graph_features=FEATURES["f01"]["node"], edge_features=FEATURES["f01"]["edge"], selection_strategy=BEST_STRATEGY["dexter_c0"], labeling_budget=500, noise_ratio=0.0, baseline_method="graphcr")
    for (ds, threshold, path), budget, seed in itertools.product(GRAPHS, BUDGETS, SEEDS):
        add(rows, "E04F6", "5.4 / Figure 6 perfect-oracle portion", ds, threshold, path, seed=seed, feature_combination="f01", graph_features=FEATURES["f01"]["node"], edge_features=FEATURES["f01"]["edge"], selection_strategy=BEST_STRATEGY[ds], labeling_budget=budget, noise_ratio=0.0, baseline_method="graphcr")
    for (ds, threshold, path), method, seed in itertools.product(GRAPHS, BASELINES, SEEDS):
        budget = int(method.rsplit("_", 1)[-1]) if method.startswith("graphcr_") else 0
        add(rows, "E05", "5.5 / Figure 7", ds, threshold, path, seed=seed, feature_combination="f01" if method.startswith("graphcr") else None, graph_features=FEATURES["f01"]["node"] if method.startswith("graphcr") else None, edge_features=FEATURES["f01"]["edge"] if method.startswith("graphcr") else None, selection_strategy=BEST_STRATEGY[ds] if method.startswith("graphcr") else None, labeling_budget=budget, noise_ratio=0.0, baseline_method=method)
        if method not in {"err_louvain", "err_louvain_sim"} and not method.startswith("graphcr"):
            rows[-1]["status"] = "blocked_missing_official_baseline_implementation"
    rows.append({
        "experiment_id": "e06-bayesian-decision-matrix", "group": "E06", "paper_section": "5.5 / Figure 8",
        "dataset": "all", "threshold": None, "input_graph": None, "input_graph_checksum": None,
        "feature_combination": None, "selection_strategy": None, "initial_training_size": None,
        "labeling_budget": None, "iteration_budget": None, "bootstrap_classifier_count": None,
        "oracle_type": "perfect", "noise_ratio": 0.0, "baseline_method": "bayesian_signed_rank",
        "random_seed": None, "seed": None, "repetition": None, "status": "pending",
        "expected_output_artifacts": ["results/comparisons/bayesian_decision_matrix.csv", "results/figures/figure_08.svg", "results/figures/figure_08.png"],
        "execution_dependencies": ["E05_complete"],
        "configuration_hash": hashlib.sha256(b"E06|bayesian_signed_rank|autorank|rope_effect_size|0.95").hexdigest(),
    })
    for (ds, threshold, path), budget, noise, seed in itertools.product(GRAPHS, BUDGETS, NOISE, SEEDS):
        add(rows, "E07", "5.6 / Figure 9", ds, threshold, path, seed=seed, feature_combination="f01", graph_features=FEATURES["f01"]["node"], edge_features=FEATURES["f01"]["edge"], selection_strategy=BEST_STRATEGY[ds], labeling_budget=budget, noise_ratio=noise, baseline_method="graphcr")
    for (ds, threshold, path), seed in itertools.product(GRAPHS, SEEDS):
        add(rows, "E08", "5.7 / Table 5", ds, threshold, path, seed=seed, feature_combination="f01", graph_features=FEATURES["f01"]["node"], edge_features=FEATURES["f01"]["edge"], selection_strategy=BEST_STRATEGY[ds], labeling_budget=2000, noise_ratio=0.0, baseline_method="graphcr", runtime_benchmark=True)
    return {
        "schema_version": 1, "generated_from": "paper, official repository commit 68c0df6c774b2ff08edc9ae2491301deb00cc583", "seeds": SEEDS,
        "paper_defaults": {"initial_training_size": 20, "iteration_budget": 20, "bootstrap_classifier_count": 100, "classifier": "RandomForest", "oracle": "perfect", "repetitions": 3},
        "feature_combinations": FEATURES, "best_strategy_by_dataset": BEST_STRATEGY,
        "proprietary_llm_exclusions": ["gpt-3.5-turbo", "gpt-4", "claude-3-opus", "proprietary fine-tuning"],
        "experiments": rows,
    }


if __name__ == "__main__":
    manifest = build()
    target = ROOT / "configs" / "experiment_manifest.yaml"
    target.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False), encoding="utf-8")
    counts: dict[str, int] = {}
    for item in manifest["experiments"]:
        counts[item["group"]] = counts.get(item["group"], 0) + 1
    print(json.dumps({"path": str(target), "experiments": len(manifest["experiments"]), "groups": counts}, indent=2))
