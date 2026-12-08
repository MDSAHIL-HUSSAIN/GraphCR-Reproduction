# Implementation Changes

The checkout under `original_source/graphCR` is untouched. `vendor/graphCR` contains the execution copy.

Changes are infrastructure-only:

1. `evaluate()` accepts an explicit random seed, bootstrap-model count, and plotting flag.
2. NumPy and Python `random` are both seeded so injected-noise edge selection and replacement values are reproducible.
3. Windows and POSIX paths, including threshold `-1`, are parsed portably.
4. Dataset reader format detection checks for any `.json` file instead of assuming the reverse-sorted first filename identifies the format.
5. `evaluate()` returns the already-computed repaired metrics in addition to preserving original TSV output.
6. Proprietary-provider client imports are lazy and occur only when `use_gpt` is enabled, so perfect-oracle execution requires no API SDK or key.
7. The public `bootstrap_selection_edge_wise` returns four values although `evaluate()` unpacks five; the selected indices already computed by the function are returned as the fifth value. They are used only for LLM pair lookup and do not alter perfect-oracle selection.
8. Diagnostic plotting is suppressed in headless batch runs without changing metric computation.
9. Kaggle notebook setup discovers the attached project by sentinel files beneath `/kaggle/input`, reports visible mount entries when none is found, and copies the immutable input into `/kaggle/working/graphcr` before execution. This replaces the failed version's single hard-coded mount-path assumption.
10. Kaggle's Python 3.13 image cannot install the legacy pinned Python 3.11 stack. Kaggle notebooks use the image's compatible scientific packages, install only missing packages without legacy pins, and print exact runtime versions. Local execution remains pinned by `requirements.txt` and `environment/environment_report.json`.
11. Kaggle dataset uploads omit empty directories. Notebook setup now creates the standard writable output directories, and dataset validation defensively creates its output parent before writing. This changes artifact plumbing only.
12. Kaggle setup copies executable project files into the writable workspace but excludes only the project's top-level dataset directory and links that immutable `data/` tree from `/kaggle/input`. Package-internal directories such as `vendor/graphCR/graphCR/data` remain copied. This prevents input graphs from being duplicated into notebook outputs while preserving the same paths and bytes seen by the experiment code.
13. The manifest runner now exits nonzero after recording any selected experiment failure, preventing Kaggle from reporting a scientifically failed shard as successful. Resume skips an experiment only when both its ID and configuration hash match, so changed configurations cannot reuse stale completion state.
14. Notebook generation accepts explicit deterministic batch count/index arguments, allowing later Kaggle versions to advance through shards instead of silently rerunning batch zero. When a flat project archive must be used, an exit handler removes the extracted immutable data copy after execution so Kaggle outputs retain results but do not duplicate inputs.

No feature definition, selection score, model search space, oracle behavior, or Algorithm 1 comparison rule was changed.
