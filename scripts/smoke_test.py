from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "graphCR"))
from graphCR.evaluation import al_famer  # noqa: E402


out = ROOT / "tmp" / "smoke"
out.mkdir(parents=True, exist_ok=True)
result = al_famer.evaluate(
    input_folder=(ROOT / "data" / "graphs" / "DS2-MusicBrainz" / "threshold_0.45").as_posix(),
    features=["pagerank", "closeness", "betweenness", "cluster_coefficient"],
    edge_features=["bridges", "betweenness", "complete_ratio"],
    model_type="random_forest", selection_strategy="bootstrap", initial_training=20,
    total_budget=40, increment_budget=20, error_edge_ratio=0.0, use_gpt=0,
    output=str(out / "result.tsv"), output_2=str(out / "initial.tsv"),
    random_seed=31, bootstrap_models=2, enable_plots=False,
)
(out / "smoke_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
