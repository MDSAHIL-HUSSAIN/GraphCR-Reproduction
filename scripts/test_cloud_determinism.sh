#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GRAPHCR_INNER_JOBS=1 GRAPHCR_COSINE_BLOCK_ROWS=4096 PYTHONHASHSEED=0
id=cfg-0244687e70d6b626
for run in a b; do
  .venv-cloud/bin/python scripts/run_local_experiment.py \
    --experiment-id "$id" --allow-completed \
    --output-dir "results/cloud/determinism_$run" \
    --artifact-dir "results/cloud/determinism_${run}_legacy"
done
.venv-cloud/bin/python - <<'PY'
import json
from pathlib import Path
root = Path.cwd()
experiment_id = "cfg-0244687e70d6b626"
a = json.loads((root / "results/cloud/determinism_a" / f"{experiment_id}.json").read_text())
b = json.loads((root / "results/cloud/determinism_b" / f"{experiment_id}.json").read_text())
metrics = ["tp", "fp", "fn", "precision", "recall", "f1"]
report = {
    "experiment_id": experiment_id,
    "PYTHONHASHSEED": 0,
    "metrics_exact": all(a[key] == b[key] for key in metrics),
    "run_a": {key: a[key] for key in metrics},
    "run_b": {key: b[key] for key in metrics},
}
output = root / "results/benchmarks/cloud_determinism_check.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2, sort_keys=True))
print(json.dumps(report, indent=2))
raise SystemExit(0 if report["metrics_exact"] else 1)
PY
