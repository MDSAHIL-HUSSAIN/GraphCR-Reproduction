# GraphCR local migration audit

The reproduction was migrated without deleting or replacing datasets, completed Kaggle outputs, checkpoints, documentation, the immutable original-source copy, or existing environments.

## Scientific scope

The audited manifest canonicalizes configurations by dataset checksum, threshold, feature definition, selection strategy, labeling budget, iteration budget, bootstrap count, oracle/noise condition, seed, source commit, and implementation version. It removes 390 redundant executions while preserving every paper target that those executions satisfy.

The main redundancy is that the same best-strategy, perfect-oracle GraphCR values are reused by the paper in its selection-strategy, oracle, baseline, noise, and runtime presentations. A single canonical run now supplies each of those paper targets.

Blocked configurations remain explicit rather than silently dropped: 468 unpublished feature-combination rows and 195 rows for missing official CLIP/MSCD implementations.

## Local environment and compatibility

The separate `.venv-local` environment uses Python 3.10.11, NumPy 1.23.3, pandas 1.5.0, SciPy 1.9.3, scikit-learn 1.1.2, NetworkX 2.8.7, joblib 1.2.0, matplotlib 3.6.2, and seaborn 0.12.2. Windows spawn-safe execution uses one subprocess per canonical experiment and atomic per-experiment result shards, avoiding concurrent JSONL writes.

WSL2 was not installed because no demonstrated compatibility or performance advantage justified adding another execution layer. The native Windows environment matches the released dependency era and completed all representative datasets.

## Equivalent performance changes

The immutable `original_source` tree is unchanged. The execution vendor copy:

- makes hyperparameter-search parallelism explicit through `GRAPHCR_INNER_JOBS`, defaulting to one;
- fixes the released code's missing `EIGENVECTOR = "eigenvector"` constant;
- aggregates bootstrap predictions without allocating an `n_unlabelled x k` float matrix;
- computes the same cosine-similarity row means in bounded row blocks;
- fixes OMP, MKL, OpenBLAS, and NumExpr threads to one in campaign workers.

A deterministic bootstrap test produced byte-identical selected examples and remaining pools. The blockwise cosine calculation was exactly equal to the original dense calculation in the test case.

Graph-feature caching and active-learning prefix reuse were investigated but not enabled: the released evaluator mutates graph objects, and budgets can change the final model trajectory. Reusing either without a stronger state-equivalence proof would risk changing the methodology.

## Artifacts

- `configs/experiment_manifest_audited.yaml`
- `results/tables/redundancy_map.json`
- `configs/execution_assignments.json`
- `environment/local_original_environment.json`
- `results/benchmarks/local_worker_benchmark.json`
- `results/benchmarks/remaining_runtime_estimate.json`
- `RUN_HANDOFF.md`
