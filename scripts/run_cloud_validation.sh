#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p results/cloud/validation results/cloud/validation_legacy logs/cloud/validation
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export GRAPHCR_INNER_JOBS=1
export GRAPHCR_COSINE_BLOCK_ROWS=4096

pids=()
for id in \
  cfg-018b04878f1fc94c \
  cfg-01395eeebc3e7021 \
  cfg-01e2528d2a7a730d \
  cfg-03d34ae1b1b8f885 \
  cfg-0244687e70d6b626
do
  .venv-cloud/bin/python scripts/run_local_experiment.py \
    --experiment-id "$id" \
    --allow-completed \
    --output-dir results/cloud/validation \
    --artifact-dir results/cloud/validation_legacy \
    > "logs/cloud/validation/$id.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
.venv-cloud/bin/python scripts/compare_cloud_validation.py || status=1
exit "$status"
