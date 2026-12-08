# Kaggle Execution Guide

Kaggle execution is CPU-only. Current official notebook documentation gives 12 hours per CPU run, 4 cores, 30 GB RAM, and 20 GB persisted `/kaggle/working`. The project is divided into dataset audit, feature analysis, active learning, perfect oracle, baselines/Bayesian analysis, robustness/runtime, and final report notebooks.

The private input dataset contains the project source and immutable prepared graphs. Each notebook copies the project into `/kaggle/working`, runs only its manifest groups, saves `run_state.json`, JSONL results, logs, and reports, and exposes them as notebook-version outputs. Batches use deterministic hash partitioning with `--batch-count` and `--batch-index`; successful IDs are skipped with `--resume`.

Authentication is checked with `kaggle kernels list --mine` without printing `kaggle.json`. Submission uses `kaggle kernels push -p <kernel-directory>`. After a successful acceptance/queue response, perform one status check, write `RUN_HANDOFF.md` and `run_state.json`, then stop monitoring.

Continuation after completion: download the exact version output with `kaggle kernels output <owner>/<slug> -p kaggle_output/<slug>`, merge validated state/artifacts, regenerate coverage, and submit only remaining hash partitions.
