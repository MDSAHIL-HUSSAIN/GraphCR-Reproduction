from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "data" / "raw" / "ALMSER" / "benchmark_tasks" / "lspc_computers"
OUTPUT = ROOT / "data" / "graphs" / "DS-WDC" / "threshold_-1"
META = {"Unnamed: 0", "source_id", "target_id", "pair_id", "label", "source", "target", "agg_score", "unsupervised_label", "_left_source", "_right_source"}


def load_pairs() -> pd.DataFrame:
    frames = []
    for path in sorted((TASK / "feature_vector_files").glob("*.csv")):
        left, right = path.stem.split("_", 1)
        current = pd.read_csv(path)
        current["_left_source"] = left; current["_right_source"] = right
        current["source"] = current["source_id"].map(lambda value: f"{left}_{value}")
        current["target"] = current["target_id"].map(lambda value: f"{right}_{value}")
        frames.append(current)
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("pair_id")
    frame["label"] = frame["label"].astype(str).str.lower().eq("true")
    true_rows = frame[frame["label"]]
    included = set(true_rows["source"]).union(true_rows["target"])
    return frame[frame["source"].isin(included) & frame["target"].isin(included)].reset_index(drop=True)


def select_labels(frame: pd.DataFrame, seed: int = 31, budget: int = 1000, k: int = 50, iteration_budget: int = 20) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    feature_cols = [c for c in frame.columns if c not in META]
    x = StandardScaler().fit_transform(frame[feature_cols].fillna(-1).to_numpy(dtype=np.float32))
    y = frame["label"].astype(int).to_numpy()
    positives = np.flatnonzero(y == 1); negatives = np.flatnonzero(y == 0)
    initial = np.concatenate([rng.choice(positives, min(10, len(positives)), replace=False), rng.choice(negatives, 10, replace=False)])
    selected = list(dict.fromkeys(initial.tolist()))
    remaining = np.ones(len(frame), dtype=bool); remaining[selected] = False
    trace = [{"iteration": 0, "selected_indices": selected.copy(), "positive_labels": int(y[selected].sum())}]
    while len(selected) < budget and remaining.any():
        train_x, train_y = x[selected], y[selected]
        candidates = np.flatnonzero(remaining)
        votes = np.zeros(len(candidates), dtype=np.float32)
        for model_index in range(k):
            boot = rng.choice(len(selected), len(selected), replace=True)
            model = DecisionTreeClassifier(random_state=seed + model_index)
            model.fit(train_x[boot], train_y[boot])
            votes += model.predict(x[candidates])
        p = votes / k
        uncertainty = p * (1 - p)
        take = min(iteration_budget, budget - len(selected), len(candidates))
        chosen = candidates[np.argsort(-uncertainty, kind="stable")[:take]]
        selected.extend(chosen.tolist()); remaining[chosen] = False
        trace.append({"iteration": len(trace), "selected_indices": chosen.tolist(), "positive_labels": int(y[chosen].sum())})
    return np.asarray(selected, dtype=int), trace


def load_records(included: set[str]) -> dict[str, dict]:
    records = {}
    for source_path in sorted((TASK / "sources").glob("*.csv")):
        source = source_path.stem
        frame = pd.read_csv(source_path, sep=";", dtype=str, encoding="latin1").fillna("")
        for _, row in frame.iterrows():
            rid = f"{source}_{row['id']}"
            if rid not in included:
                continue
            data = row.to_dict(); data["srcId"] = source; data["recId"] = data.pop("cluster_id")
            records[rid] = data
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Independently reconstruct the paper's WDC graph")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = load_pairs(); feature_cols = [c for c in frame.columns if c not in META]
    x = frame[feature_cols].fillna(-1).to_numpy(dtype=np.float32); y = frame["label"].astype(int).to_numpy()
    selected, trace = select_labels(frame, seed=args.seed)
    base = RandomForestClassifier(random_state=args.seed, n_jobs=-1)
    calibrated = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    calibrated.fit(x[selected], y[selected])
    probabilities = calibrated.predict_proba(x)[:, 1]
    predictions = calibrated.predict(x).astype(bool)
    included = set(frame["source"]).union(frame["target"])
    records = load_records(included); graph_id = "graphcr-wdc-minus-one"
    with (OUTPUT / "vertices.json").open("w", encoding="utf-8") as stream:
        for rid, data in records.items():
            stream.write(json.dumps({"id": rid, "data": data, "meta": {"label": "", "graphs": [graph_id]}}, ensure_ascii=False) + "\n")
    with (OUTPUT / "edges.json").open("w", encoding="utf-8") as stream:
        for index in np.flatnonzero(predictions):
            row = frame.iloc[index]
            source, target = str(row["source"]), str(row["target"])
            if source not in records or target not in records: continue
            stream.write(json.dumps({"id": f"wdc-edge-{index}", "source": source, "target": target, "data": {"value": float(probabilities[index])}, "meta": {"label": "value", "graphs": [graph_id]}}) + "\n")
    (OUTPUT / "graphHeads.json").write_text(json.dumps({"id": graph_id, "data": {}, "meta": {}}) + "\n", encoding="utf-8")
    (ROOT / "checkpoints" / "wdc_active_learning_trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    report = {"records": len(records), "candidate_pairs": len(frame), "selected_labels": len(selected), "selected_positive": int(y[selected].sum()), "predicted_edges": int(predictions.sum()), "seed": args.seed, "budget": 1000, "k": 50, "iteration_budget": 20, "calibration_folds": 3, "status": "independently_reimplemented_from_paper_protocol"}
    (OUTPUT / "PREPARATION_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
