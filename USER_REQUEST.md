# GraphCR — Complete Zero-Cost Research Paper Reproduction

## 1. Role and Objective

Act as a senior machine learning research engineer, scientific software engineer and research reproducibility specialist.

Your task is to perform a complete, faithful and scientifically defensible reproduction of the following research paper:

**Graph Metrics-driven Record Cluster Repair meets LLM-based active learning**

Authors: Victor Christen, Daniel Obraczka, Marvin Hofer, Martin Franke and Erhard Rahm.

Journal: ACM Journal of Data and Information Quality, Volume 17, Issue 2, Article 7, June 2025.

DOI: https://doi.org/10.1145/3735511

### Primary resources

- Research paper: `graphCR.pdf`, attached or available in the current project directory.
- Official implementation: https://github.com/vicolinho/graphCR
- Author-provided datasets: https://www.dropbox.com/scl/fo/xtawtr2qbeckt0esu5v0h/h?rlkey=6lkz7hwsyhnqgyhg9quh7pp96&dl=0
- WDC precomputed similarity features: http://data.dws.informatik.uni-mannheim.de/benchmarkmatchingtasks/almser_gen_data/

Verify these resources against the paper's Availability section and official repository before proceeding.

The ultimate objective is to establish a reliable, fully documented baseline that will later serve as the foundation for proposing a genuine research novelty and improving GraphCR's architecture.

For now, strictly focus on reproducing, understanding, benchmarking and documenting the original methodology.

Do not introduce new research contributions or architectural modifications.

---

## 2. Mandatory Zero-Cost Constraint

I have no budget for paid computational services, proprietary LLM APIs or model fine-tuning.

The complete project must operate at zero monetary cost.

Use:

- Free Kaggle CPU resources.
- Local computational resources where appropriate.
- Original benchmark datasets.
- Original open-source implementation.
- Perfect ground-truth oracle.

Do not:

- Request OpenAI API keys.
- Request Anthropic API keys.
- Make paid LLM API calls.
- Initiate proprietary model fine-tuning.
- Purchase cloud computing resources.
- Require paid subscriptions.
- Replace the original LLMs with alternative open-source LLMs.
- Introduce local LLM inference unnecessarily.

The perfect oracle is the original paper's default experimental configuration and must be used for all applicable experiments.

The LLM-based oracle is an auxiliary labeling mechanism, not a requirement for the core GraphCR methodology.

For Section 5.4:

- Reproduce every perfect-oracle configuration.
- Investigate whether the authors provide cached LLM labels, original prediction artifacts or completed experimental outputs.
- Reuse original cached labels only if their provenance and correspondence to the selected record pairs, model configurations and experimental protocol can be verified.
- If valid replay artifacts are unavailable, mark the proprietary LLM experiments as excluded due to the zero-cost constraint.
- Preserve published LLM results as reference values only.

Do not present perfect-oracle results as reproduced LLM results.

The objective is complete reproduction of all zero-cost experiments and the core GraphCR methodology, with transparent documentation of proprietary LLM experiments that cannot be reproduced.

---

## 3. Non-Negotiable Reproduction Requirements

I require a COMPLETE reproduction of every applicable non-LLM experiment.

Do not:

- Reduce dataset sizes.
- Use 1%, 5% or 10% dataset samples as substitutes for full experiments.
- Reduce labeling budgets.
- Reduce the number of bootstrap classifiers to save time.
- Reduce the number of repetitions.
- Skip difficult or computationally expensive configurations.
- Simplify the original algorithms.
- Substitute the original datasets.
- Fabricate metrics.
- Claim an experiment has completed merely because its implementation exists.
- Introduce architectural improvements during reproduction.

Small technical smoke tests are permitted exclusively to verify environment compatibility and prevent avoidable execution failures before launching the complete experiments.

I do not want a workflow where I repeatedly ask you to implement the next experiment.

Prepare the entire reproduction project, datasets, experiment configurations, notebooks, evaluation scripts and documentation upfront.

All experimental groups must be prepared before the first long-running Kaggle execution is submitted.

Execution may be divided across multiple Kaggle sessions if required, but the experimental scope must not be reduced.

---

## 4. Thoroughly Analyze the Research Paper

Read the complete attached 25-page PDF.

Analyze:

- Section 2: Preliminaries.
- Section 3: Related work.
- Section 4: Graph-based cluster repair.
- Section 4.1: Feature generation.
- Section 4.2: Cluster characteristic-aware active learning.
- Section 4.3: Iterative cluster resolution.
- Algorithm 1.
- Section 5: Evaluation.
- All mathematical equations.
- All tables.
- All figures and figure legends.
- Availability section.
- Appendix A: Linkage configuration.
- Relevant cited methods.

Inspect the actual PDF figures and tables, not just extracted text, because several experimental parameters are specified in plot legends and captions.

Document the original architecture, information flow, mathematical formulation, algorithmic assumptions and complexity.

Create a mapping between the paper's methodology and the corresponding source code implementation.

Do not silently resolve discrepancies between the paper and repository.

Record all discrepancies and determine the most faithful resolution based on available evidence.

The research paper and verified author-provided artifacts are the primary sources of truth.

---

## 5. Use the Official Source Code

Clone:

https://github.com/vicolinho/graphCR

Record:

- Repository URL.
- Git commit hash.
- Branch.
- Download date.
- License, where available.
- Original dependencies.
- Original directory structure.

Preserve an untouched copy of the official implementation.

Inspect the entire repository, particularly:

- `graphCR.evaluation.al_famer`
- `graphCR.evaluation.al_experiments`
- Graph feature extraction.
- Active learning.
- Bootstrap classifier training.
- Similarity graph readers.
- Cluster resolution.
- Evaluation utilities.
- Existing baseline implementations.
- Dataset preparation scripts.
- `pyproject.toml`
- `poetry.lock`

Verify the actual filenames and function signatures before using them.

The original repository reportedly provides an `evaluate()` entry point in `graphCR.evaluation.al_famer`. Inspect and use it wherever appropriate.

Identify hardcoded local paths, outdated dependencies, incomplete experiment configurations and platform-specific assumptions.

### Important implementation principle

Do not rewrite GraphCR from scratch if its original implementation already exists.

Reuse the authors' scientific implementation.

Make only the minimum changes necessary for:

- Portable file paths.
- Dependency compatibility.
- Kaggle execution.
- Experiment configuration.
- Logging.
- Result persistence.
- Checkpointing.
- Automated orchestration.

Keep infrastructure changes separate from scientific algorithm changes.

If an essential component is missing, first search the authors' other repositories and the referenced original implementations.

Only independently reimplement a component when necessary, and document that decision explicitly.

Do not overengineer the reproduction framework.

---

## 6. Acquire All Original Datasets

Use the authors' original prepared datasets and similarity graphs whenever available.

Do not unnecessarily regenerate similarity graphs from raw records if the original graphs can be downloaded.

The required dataset configurations are:

| Dataset | Approximate records | Ground-truth matches |
|---|---:|---:|
| Dexter C0 | 21,000 | 368,500 |
| Dexter C50 | 21,000 | 38,000 |
| Dexter C100 | 21,000 | 16,000 |
| MusicBrainz | 20,000 | 16,250 |
| WDC | 5,300 | 6,800 |

These are approximate published reference statistics. Verify the actual values from the downloaded datasets.

### Required similarity graph configurations

| Dataset | Thresholds |
|---|---|
| Dexter C0 | 0.3, 0.5, 0.7 |
| Dexter C50 | 0.3, 0.5, 0.7 |
| Dexter C100 | 0.3, 0.5, 0.7 |
| MusicBrainz | 0.35, 0.40, 0.45 |
| WDC | -1, denoting no threshold |

There are 13 similarity graph configurations.

Acquire and verify every configuration.

For each dataset and graph, document:

- Download source.
- Dataset version.
- License.
- File checksum.
- Number of records.
- Number of data sources.
- Number of graph vertices.
- Number of graph edges.
- Number of connected components.
- Average component size.
- Average number of edges per component.
- Ground-truth match count.
- Similarity score distribution.
- Duplicate characteristics.
- Initial precision, recall and F1-score.

Compare these statistics against Tables 2 and 5 of the paper.

Keep the original dataset files immutable.

### WDC preparation

Use the original prepared WDC graph if available.

Otherwise, reconstruct it using the exact WDC hard-drive subset and Almser precomputed similarity features specified in Section 5.1.2 and Appendix A.

Preserve:

- Four data sources.
- Original similarity features.
- Random Forest classifier.
- Original Mozafari active learning strategy.
- Labeling budget of 1000.
- Bootstrap classifier count k = 50.
- Iteration budget = 20.
- Three-fold cross-validation calibration.
- Match probabilities as graph edge weights.
- No additional similarity threshold.

Do not introduce FAISS, embedding models, alternative blockers or different similarity functions.

If the exact dataset variant or original graph cannot be obtained, explicitly document the limitation rather than silently substituting another dataset.

---

## 7. Reproduce the Original Environment

The original authors used:

- AMD Ryzen 7 PRO 7840U CPU.
- Eight CPU cores.
- 32 GB RAM.
- scikit-learn 1.1.2.
- NetworkX 2.8.2.

Use free Kaggle CPU notebooks as the primary experiment environment.

GraphCR does not require GPU acceleration for its core methodology.

Do not enable GPU or TPU acceleration unnecessarily.

Inspect the original Poetry environment and determine compatible dependency versions.

Where possible, preserve the original:

- Python version.
- NumPy version.
- scikit-learn version.
- NetworkX version.
- SciPy version.
- Pandas version.
- Other scientific dependencies.

Kaggle's default Python version may be newer than the version supported by the original GraphCR repository.

If necessary, create an isolated compatible Python environment.

Do not blindly upgrade old dependencies until the code runs.

For every compatibility modification, document:

1. Original dependency.
2. Replacement dependency.
3. Reason for replacement.
4. Potential scientific impact.
5. Validation of equivalent behavior.

Create:

- Pinned dependency requirements.
- Environment setup script.
- Environment verification script.
- Hardware and dependency report.

Keep the Kaggle CLI environment separate from GraphCR's scientific execution environment when their Python requirements differ.

---

## 8. Create the Complete Experiment Manifest

Create a machine-readable experiment manifest before launching any long-running experiments.

Suggested filename:

`configs/experiment_manifest.yaml`

Each experiment must contain:

- Unique experiment ID.
- Paper section.
- Associated table or figure.
- Dataset.
- Similarity threshold.
- Input graph checksum.
- Graph feature combination.
- Active learning strategy.
- Initial training size.
- Labeling budget.
- Iteration budget.
- Bootstrap classifier count.
- Oracle type.
- Noise ratio.
- Baseline method.
- Random seed.
- Repetition number.
- Expected output artifacts.
- Execution dependencies.
- Current status.

Determine the exact number of required experiments based on the paper, repository and available supplementary materials.

Do not invent missing experimental configurations.

If a configuration is undocumented, investigate the source code and author-provided results before making an assumption.

Explicitly label unresolved configurations.

The experiment manifest must be the single source of truth for the entire reproduction.

---

## 9. Preserve the Original GraphCR Architecture

Faithfully reproduce the architecture described in Section 4.

### Feature generation

Preserve all original graph metrics:

0. PageRank.
1. Closeness centrality.
2. Node betweenness centrality.
3. Clustering coefficient.
4. Normal link ratio.
5. Strong link ratio.
6. Similarity.
7. Bridge.
8. Edge betweenness centrality.
9. Complete ratio.
10. Weighted degree.

Verify the exact mapping between the paper's feature identifiers and the source implementation.

Preserve:

- Node-to-edge feature transformation.
- Absolute differences between adjacent node features.
- Original graph metric definitions.
- Link categorization.
- Weak-link removal.
- Unique edge feature vector handling.
- Feature ordering.
- Original normalization and scaling.

### Active learning

Preserve:

- Bootstrap uncertainty estimation.
- Cluster-size distribution weighting.
- Cosine-distance diversity.
- Original informativeness score.
- Sample selection ordering.
- Original Random Forest training procedure.

The paper specifies:

- Bootstrap classifier count k = 100.
- Iteration labeling budget = 20.
- Perfect oracle as the default.
- Random Forest classifier.

The repository documentation identifies an initial training size of 20. Verify this against the actual experimental configuration.

Do not confuse the WDC graph-construction value k = 50 with GraphCR's default k = 100.

### Perfect oracle

Use existing ground-truth labels to answer only the record-pair queries selected by the active learning mechanism.

Respect the original labeling budget.

Do not expose additional ground-truth information to the classifier beyond what the experimental protocol permits.

Ground truth may be used separately for evaluation.

Do not train the classifier on the entire labeled dataset as a shortcut.

### Iterative cluster resolution

Preserve Algorithm 1 exactly, including:

- Match and non-match classification.
- Repaired cluster initialization.
- Support calculation.
- Record reassignment.
- Iterative convergence.
- Processing order.
- Tie-handling behavior.

Do not modify the original cluster repair mechanism.

---

## 10. Experiment E01 — Dataset and Initial Graph Verification

Paper section: 5.1.

Target: Tables 2 and 3, relevant statistics from Table 5, and Appendix A.

Reproduce:

- Dataset statistics.
- Initial similarity graph statistics.
- Ground-truth match counts.
- Initial precision.
- Initial recall.
- Initial micro F1-score.
- Connected component statistics.
- Average component sizes.
- Average number of edges per component.

Generate:

- `table_02_dataset_statistics.csv`
- `initial_graph_metrics.csv`
- `dataset_verification.md`

Document the original linkage configurations described in Table 6.

---

## 11. Experiment E02 — Graph Metric Analysis

Paper section: 5.2.

Target: Figure 4.

The authors evaluate eight graph metric feature combinations.

The four combinations displayed in Figure 4 are:

- 0/1/2/3/4/5/6/7/8/9
- 0/1/2/3/4/5/6/7/8/9/10
- 0/1/4/5/6/7/8/9
- 4/5/6

Recover the remaining four combinations from the original source code, experiment configurations or supplementary artifacts.

Do not arbitrarily invent them.

Execute all verified combinations using:

- All five dataset configurations.
- All 13 similarity graphs.
- All original labeling budgets.
- Perfect oracle.
- Original bootstrap selection strategy.
- Three repetitions.

Reproduce:

- Precision.
- Recall.
- Micro F1-score.
- Average feature combination rankings.
- Performance aggregated across labeling budgets.
- Variability across repetitions.

Generate Figure 4 from actual reproduced results.

Preserve results for all eight combinations, even if the original figure displays only four.

If some original combinations cannot be recovered, document the exact missing configurations and resulting coverage limitation.

---

## 12. Experiment E03 — Cluster-Specific Active Learning

Paper section: 5.3.

Target: Figure 5.

Compare:

1. Original bootstrap active learning.
2. Extended cluster-specific bootstrap active learning.

Verify the corresponding source code identifiers, including `bootstrap` and `bootstrap_comb`, where applicable.

Use:

- All 13 similarity graphs.
- Labeling budgets 1000, 1500 and 2000.
- Feature combination 0/1/2/3/4/5/6/7/8/9.
- Perfect oracle.
- Original k = 100.
- Original iteration budget = 20.
- Three repetitions.

The nominal matrix contains:

13 × 3 × 2 × 3 = 234 logical configurations, including repetitions.

Reproduce:

- F1-score comparisons.
- Initial similarity graph reference performance.
- Performance across clean and dirty datasets.
- Effect of labeling budget.
- Threshold sensitivity.
- Performance differences between the selection strategies.

Determine and document the original dataset-specific strategy selection used in subsequent experiments.

Generate Figure 5.

---

## 13. Experiment E04 — Perfect-Oracle Portion of LLM Evaluation

Paper section: 5.4.

Targets: Table 4 and Figure 6.

Due to the mandatory zero-cost constraint, do not invoke proprietary LLMs.

### Table 4

Reproduce the perfect-oracle experiments for:

- Dexter C0.
- Thresholds 0.3, 0.5 and 0.7.
- Labeling budget 500.
- Original graph feature configuration.
- Original active learning settings.
- Three repetitions.

### Figure 6

Reproduce all perfect-oracle results using:

- All five dataset configurations.
- All 13 similarity graphs.
- Labeling budgets 1000, 1500 and 2000.
- Original graph feature configuration.
- Original dataset-specific active learning strategy.
- Three repetitions.

Reuse previously completed perfect-oracle results only when the complete configuration is scientifically identical.

Investigate the availability of original cached LLM labels and outputs.

If no scientifically valid replay artifacts exist:

- Mark GPT-3.5 Turbo experiments as excluded.
- Mark GPT-4 experiments as excluded.
- Mark Claude 3 Opus experiments as excluded.
- Mark proprietary fine-tuning experiments as excluded.

Record the reason as the zero-cost constraint and unavailable original replay artifacts.

Published proprietary LLM metrics may appear in clearly labeled reference columns or comparison plots.

Do not present them as results generated by our reproduction.

Generate the reproducible portions of Table 4 and Figure 6, explicitly distinguishing reproduced values from published references.

---

## 14. Experiment E05 — Comparison with Existing Repair Methods

Paper section: 5.5.

Target: Figure 7.

Reproduce every original competing cluster repair method:

1. CLIP.
2. MSCD-AP.
3. MSCD S-LINK.
4. MSCD C-LINK.
5. MSCD A-LINK.
6. err-louvain.
7. err-louvain-sim.
8. GraphCR-1000.
9. GraphCR-1500.
10. GraphCR-2000.

Preserve the original parameters:

- CLIP: parameter-free greedy algorithm.
- MSCD-AP: original parameter adaptation procedure.
- MSCD hierarchical clustering: original merging threshold policy.
- err-louvain: error threshold 0.2.
- err-louvain-sim: error threshold 0.3.
- GraphCR: perfect oracle and original graph feature combination.

Verify how each baseline handles WDC's no-threshold configuration.

Use original baseline implementations wherever available.

If implementations are not present in the GraphCR repository, obtain the appropriate original referenced implementations.

Independently reproduce missing baselines only when necessary, following their original mathematical formulations.

Use the same input graphs and evaluation protocol for every competing method.

Execute all applicable datasets, thresholds and repetitions.

Generate Figure 7 and the underlying comparison tables.

---

## 15. Experiment E06 — Bayesian Statistical Comparison

Paper section: 5.5.

Target: Figure 8.

Reproduce the authors' Bayesian statistical analysis using Autorank or the verified equivalent implementation.

Preserve:

- Bayesian signed-rank test.
- Paired comparisons across dataset and threshold configurations.
- Original repetition aggregation.
- Region of practical equivalence (ROPE).
- Original effect-size-based ROPE configuration.
- Posterior decision threshold of 95%.

Reproduce the complete decision matrix comparing all ten approaches from Figure 8.

Classify comparisons as:

- Better.
- Worse.
- Equivalent.
- Inconclusive.

Save:

- Input performance matrix.
- Posterior probability matrices.
- ROPE configuration.
- Pairwise statistical decisions.
- Decision matrix visualization.

Do not replace the Bayesian analysis with conventional hypothesis testing.

Do not claim statistical superiority without the corresponding evidence.

---

## 16. Experiment E07 — Robustness to Noisy Similarities

Paper section: 5.6.

Target: Figure 9.

Reproduce the original noise injection methodology.

Randomly select the specified proportion of graph edges and replace their similarities with random values between 0 and 1.

Use all original error ratios:

- 0.0
- 0.1
- 0.2
- 0.5

Use:

- All five dataset configurations.
- All 13 similarity graphs.
- Labeling budgets 1000, 1500 and 2000.
- Original graph feature configuration.
- Original dataset-specific active learning strategies.
- Perfect oracle.
- Three repetitions.

The nominal matrix contains:

13 × 3 × 4 × 3 = 468 logical configurations, including repetitions.

Verify this against the original experimental protocol.

Do not unnecessarily rerun scientifically identical zero-noise configurations when valid results already exist.

Preserve the exact stage at which noise is introduced.

Use immutable copies of the original graphs.

Save the random seeds, affected edges and replacement similarity values.

Generate:

- F1-score versus labeling budget.
- F1-score versus noise ratio.
- Threshold sensitivity analysis.
- Robustness across datasets.
- Variability across repetitions.

Reproduce Figure 9.

---

## 17. Experiment E08 — Runtime Analysis

Paper section: 5.7.

Target: Table 5.

Reproduce the runtime experiments for all 13 similarity graph configurations.

Use the original labeling budget of 2000.

Measure:

- Number of initial clusters.
- Average number of vertices per cluster.
- Average number of edges per cluster.
- Feature generation time.
- Active learning time.
- Classifier training time.
- Iterative cluster resolution time.
- Complete workflow execution time.

Additionally record:

- Peak RAM usage.
- CPU utilization.
- CPU model.
- CPU core count.
- Thread count.
- Available RAM.

Clearly distinguish additional diagnostics from the original published metrics.

Preserve the original timing boundaries.

Exclude unrelated dependency installation and dataset download time from algorithm runtime measurements.

Do not compare cached feature generation times against the paper's uncached feature generation times.

If experiments are executed concurrently, perform dedicated controlled runtime benchmarks where necessary.

The original authors used different hardware, so exact runtime equality is not expected.

Report the actual hardware differences and their implications.

---

## 18. Complete Experimental Coverage

The final coverage report must include:

| Paper section | Experimental scope |
|---|---|
| 5.1 | All datasets, thresholds and original configurations |
| 5.2 | All eight graph feature combinations |
| 5.3 | Both active learning strategies |
| 5.4 | All perfect-oracle results; proprietary LLM exclusions documented |
| 5.5 | All original competing baselines |
| 5.5 | Complete Bayesian decision matrix |
| 5.6 | All original noise configurations |
| 5.7 | Complete runtime analysis |

The paper specifies three repetitions per experiment.

Preserve this requirement and verify the original aggregation methodology.

Do not select only the best-performing run.

Save individual repetition results before aggregation.

Recover the authors' seeds wherever possible.

If unavailable, use a documented fixed set of three seeds and acknowledge this limitation.

Preserve the original micro F1-score calculation.

Validate pairwise cluster evaluation, including matches implied by transitive closure.

Do not confuse macro F1, average F1 across repetitions and micro F1.

---

## 19. Automated Experiment Runner

Create a unified execution runner around the original implementation.

Suggested command:

`python run_all.py --config configs/experiment_manifest.yaml --resume`

The runner must automatically:

1. Validate the environment.
2. Validate all datasets.
3. Load the original similarity graphs.
4. Prepare required graph features.
5. Resolve experiment dependencies.
6. Execute every pending experiment.
7. Save every repetition.
8. Calculate evaluation metrics.
9. Generate result tables and figures.
10. Compare against published values.
11. Update execution status and coverage.

The complete experimental suite must be configurable through the manifest.

Do not require manual changes to source code between experiments.

### Execution efficiency

Use scientifically valid artifact reuse wherever possible:

- Immutable similarity graphs.
- Unchanged graph features.
- Ground-truth lookup structures.
- Identical completed configurations.
- Shared baseline results.

Cache keys must include every parameter affecting the corresponding artifact.

Do not reuse stochastic results across independent repetitions.

Do not assume a budget-2000 active learning run can replace independent budget-1000 and budget-1500 experiments unless the original protocol establishes their equivalence.

Do not reduce k, labeling budgets, datasets or repetitions to achieve faster execution.

Optimize infrastructure and redundant computations, not the scientific methodology.

---

## 20. Professional Kaggle Notebook Structure

Create professionally organized research notebooks.

The primary project notebook title should be:

**GraphCR | Complete Paper Reproduction (ACM JDIQ 2025)**

Primary slug:

`graphcr-complete-paper-reproduction`

Use one master notebook if the entire workload can reasonably fit within Kaggle's execution limits.

Otherwise, create a coordinated suite with these titles:

- GraphCR | 00 — Reproduction Overview & Dataset Audit
- GraphCR | 01 — Graph Metrics & Feature Ablation
- GraphCR | 02 — Cluster-Aware Active Learning
- GraphCR | 03 — Perfect Oracle Evaluation
- GraphCR | 04 — Baseline & Bayesian Comparison
- GraphCR | 05 — Noise Robustness & Runtime
- GraphCR | 06 — Final Results & Reproduction Report

These names describe experimental groups, not incremental development stages.

Prepare all notebook source files before the first submission.

### Notebook presentation requirements

Every notebook must contain:

1. Professional title.
2. Original paper citation.
3. Original authors.
4. Journal and publication date.
5. DOI.
6. Original GitHub repository link.
7. Notebook objective.
8. Experimental scope.
9. Concise table of contents.
10. Methodology summary.
11. Configuration details.
12. Actual execution logs.
13. Results and visualizations.
14. Reproduction limitations.
15. Output artifact descriptions.

Use clear numbered Markdown headings.

Use modular, readable and appropriately commented code.

Avoid:

- Excessive emojis.
- Decorative banners.
- Generic AI-generated descriptions.
- Thousands of lines of unnecessary inline code.
- Empty sections claiming future results.
- Unnecessary software abstractions.

Use clean academic plots with readable labels, consistent styling, appropriate legends and clear captions.

The notebooks should be suitable for presentation to a research supervisor and for supporting a future research publication.

### Suggested notebook sections

- 01 — Research Overview
- 02 — Environment and Hardware
- 03 — Dataset Acquisition and Verification
- 04 — Original Methodology
- 05 — Experimental Configuration
- 06 — Full Experiment Execution
- 07 — Evaluation Results
- 08 — Published vs. Reproduced Comparison
- 09 — Reproduction Status
- 10 — Saved Artifacts and Resume Information

Keep notebook orchestration separate from reusable scientific code.

---

## 21. Kaggle Authentication and Execution

Use the official Kaggle CLI and the existing authenticated Kaggle account on my local machine.

Verify authentication without exposing credentials.

Inspect the installed CLI version and available commands before using them.

Use appropriate Kaggle notebook metadata and submission commands.

Keep notebooks and uploaded datasets private by default.

Respect original dataset licenses and redistribution restrictions.

Use CPU execution.

Enable internet access only where necessary.

Use:

- `/kaggle/input` for immutable attached inputs.
- `/kaggle/working` for generated artifacts.

Inspect current Kaggle limits, including:

- Maximum notebook session duration.
- Available RAM.
- Available CPU cores.
- Storage limits.
- Concurrent execution restrictions.
- Applicable quotas.

If the complete suite exceeds session limits, automatically partition it into scientifically independent experiment batches.

Do not assume that all notebooks can run concurrently.

Prepare the dependency order and submission schedule.

Submit all currently feasible independent batches without violating platform limits.

Do not require me to manually configure every dataset or individual experiment.

---

## 22. Checkpointing and Recovery

The full suite may require multiple Kaggle sessions.

Implement reliable checkpointing at experiment or repetition boundaries.

Save:

- Completed experiment IDs.
- Experiment configurations.
- Random seeds.
- Raw metrics.
- Active learning selections.
- Model artifacts, where applicable.
- Graph feature artifacts.
- Execution logs.
- Failure information.
- Configuration hashes.
- Completion status.

Ensure outputs are persisted to durable storage.

Do not assume `/kaggle/working` will survive an interrupted session.

Use saved notebook outputs or another authorized private persistent artifact mechanism.

Where mid-session persistent checkpointing cannot be guaranteed, use sufficiently small independent execution batches to reduce lost work.

Do not unnecessarily restart successfully completed experiments.

The resume mechanism must verify existing artifacts and execute only incomplete or invalid configurations.

Record the precise reason for every failed or blocked experiment.

Do not silently skip failures.

---

## 23. CRITICAL — Non-Blocking Kaggle Execution Protocol

This is a mandatory operational requirement.

I do not want Codex to remain active or continuously monitor Kaggle while experiments execute.

### Phase A — Complete preparation

In the current Codex task:

1. Read the paper.
2. Inspect and clone the official repository.
3. Acquire and verify all available datasets.
4. Prepare the complete experiment manifest.
5. Configure the original scientific environment.
6. Implement the complete experiment runner.
7. Create every required notebook.
8. Prepare notebook metadata.
9. Implement checkpointing and resume functionality.
10. Prepare the documentation.
11. Perform short technical verification.
12. Submit the currently feasible long-running Kaggle execution batches.

Do not stop after merely preparing a plan.

Do not ask for routine approval between development steps.

### Phase B — Submit and immediately stop

Submit the Kaggle notebook using the official CLI.

For example:

`kaggle kernels push -p <notebook-directory>`

Verify that Kaggle has accepted the execution.

A single immediate status verification is permitted.

Once the notebook execution is successfully submitted or queued:

- Immediately stop your current Codex task.
- End the current turn.
- Return control to me.
- Do not continuously poll Kaggle.
- Do not use sleep commands to wait.
- Do not maintain a monitoring loop.
- Do not continuously stream remote logs.
- Do not keep a local process occupied waiting for completion.
- Do not repeatedly check execution status.
- Do not claim the experiments have completed.

The Kaggle execution must continue independently after Codex stops.

### Required handoff

Create a durable local file:

`RUN_HANDOFF.md`

Also maintain:

`run_state.json`

The handoff must include:

- Notebook title.
- Notebook URL.
- Notebook slug.
- Notebook version or execution identifier.
- Submission timestamp.
- Current status.
- Submitted experimental groups.
- Total planned experiments.
- Total planned repetitions.
- Pending experimental groups.
- Expected output artifacts.
- Known blockers.
- Instructions for checking Kaggle execution.
- Exact continuation command or prompt.

Conclude your response with:

"The GraphCR reproduction has been submitted to Kaggle successfully. Please check the notebook execution and notify me when it finishes or encounters an error. I have stopped monitoring the execution."

If submission fails, fix immediate submission problems where possible.

If authentication or another user-controlled requirement prevents submission, report the exact blocker and stop.

Do not falsely claim successful submission.

### Phase C — Resume only when I notify you

After I explicitly inform you that Kaggle has completed or failed:

1. Read `RUN_HANDOFF.md`.
2. Read `run_state.json`.
3. Read the experiment manifest.
4. Retrieve the submitted notebook's exact version and outputs.
5. Inspect execution logs.
6. Validate completed experiments.
7. Identify missing, failed or invalid experiments.
8. Correct implementation or infrastructure failures.
9. Restore valid artifacts.
10. Submit the remaining execution batches if required.

After submitting another long-running batch, immediately stop again.

Never continuously wait for Kaggle.

### Phase D — Final verification

When all applicable experiments have completed, perform the complete scientific analysis and documentation.

Do not introduce research novelty during reproduction.

---

## 24. Save All Experimental Results

Store raw results in a consistent machine-readable format.

Every experimental result row must contain:

- Experiment ID.
- Dataset.
- Threshold.
- Feature combination.
- Active learning strategy.
- Labeling budget.
- Oracle.
- Noise ratio.
- Baseline algorithm.
- Seed.
- Repetition.
- True positives.
- False positives.
- False negatives.
- Precision.
- Recall.
- Micro F1-score.
- Runtime.
- Peak memory, where measured.
- Configuration hash.
- Source commit.
- Execution status.

Maintain separate directories for:

- Published reference values.
- Raw reproduced results.
- Aggregated results.
- Comparison tables.
- Figures.
- Model artifacts.
- Checkpoints.
- Execution logs.

Never place manually copied published results in the actual reproduced-results directory.

When reference values are extracted from a published figure, label them as approximate digitized values.

Document their extraction method and precision.

---

## 25. Reproduce All Applicable Tables and Figures

### Published tables

- Table 1 — Graph metric-based features.
- Table 2 — Dataset statistics.
- Table 3 — Evaluation configurations.
- Table 4 — Perfect-oracle results and clearly labeled published LLM references.
- Table 5 — Runtime analysis.
- Table 6 — Linkage configurations.

Tables 1, 3 and 6 primarily document the original methodology and configuration. Do not misrepresent them as newly measured experiments.

### Published figures

- Figure 1 — Overall entity resolution and cluster repair process.
- Figure 2 — GraphCR architecture.
- Figure 3 — Iterative cluster resolution example.
- Figure 4 — Graph metric feature comparison.
- Figure 5 — Active learning comparison.
- Figure 6 — Perfect-oracle results and clearly identified published LLM references.
- Figure 7 — Existing baseline comparison.
- Figure 8 — Bayesian statistical decision matrix.
- Figure 9 — Noise robustness analysis.

Figures 1–3 should be documented or recreated as explanatory diagrams.

Figures 4–9 must be generated using actual experimental outputs for the reproducible portions.

Do not fabricate missing proprietary LLM results.

Export publication-quality plots as:

- PNG at 300 DPI or higher.
- SVG or PDF.
- Underlying numerical CSV files.

Preserve the meaning of the original axes, legends, thresholds, budgets and aggregation methods.

Generate side-by-side published-versus-reproduced comparisons wherever reference values are available.

---

## 26. Published Versus Reproduced Comparison

For every reported result, record:

- Paper section.
- Table or figure.
- Dataset.
- Experiment configuration.
- Published value.
- Reproduced value.
- Absolute difference.
- Relative difference, where meaningful.
- Variability across repetitions.
- Justified reproduction tolerance.
- Reproduction status.
- Explanation of discrepancies.

Use appropriate statuses:

- Reproduced exactly.
- Reproduced within justified tolerance.
- Executed with different results.
- Approximate reproduction.
- Independently reimplemented.
- Excluded due to zero-cost constraint.
- Blocked by missing data.
- Blocked by missing methodological information.
- Execution failed.
- Pending.
- Not applicable.

Investigate discrepancies involving:

- Dataset versions.
- Similarity graph differences.
- Random seeds.
- Dependency versions.
- Feature definitions.
- Random Forest hyperparameters.
- Active learning behavior.
- Graph processing.
- Evaluation methodology.
- Runtime hardware differences.

Do not tune the algorithm against published test results until the values match.

Do not arbitrarily choose broad tolerances to declare success.

A lower reproduced score is acceptable when scientifically justified and transparently documented.

---

## 27. Complete Research Documentation

Documentation is a mandatory deliverable.

Create the following files.

### README.md

Include:

- Project overview.
- Research paper citation.
- Reproduction objectives.
- Repository organization.
- Installation instructions.
- Dataset acquisition.
- Kaggle execution.
- Experiment coverage.
- Current reproduction status.
- Actual results summary.
- Resume instructions.
- Zero-cost constraint.
- Known limitations.

### docs/PAPER_ANALYSIS.md

Explain:

- Original research contributions.
- GraphCR architecture.
- Mathematical formulations.
- Graph features.
- Active learning.
- Perfect oracle.
- Random Forest training.
- Iterative cluster resolution.
- Complexity.
- Methodological assumptions.

### docs/PAPER_TO_CODE_MAPPING.md

Map each major equation, algorithm and methodology section to the corresponding original code file and function.

### docs/DATASET_DOCUMENTATION.md

Document original dataset sources, licenses, versions, graph configurations, preprocessing, checksums and validation results.

### docs/EXPERIMENT_PROTOCOL.md

Document all experiment matrices, labeling budgets, thresholds, graph features, seeds, repetitions and evaluation procedures.

### docs/KAGGLE_EXECUTION_GUIDE.md

Document notebook naming, hardware, dependencies, authentication, submission, execution order and recovery.

### docs/IMPLEMENTATION_CHANGES.md

Document every modification to the official implementation.

Distinguish infrastructure compatibility changes from scientific changes.

### docs/REPRODUCTION_LIMITATIONS.md

Document missing artifacts, undocumented configurations, dependency differences and excluded proprietary LLM experiments.

### reports/REPRODUCTION_REPORT.md

Generate a professional final scientific reproduction report containing:

1. Executive summary.
2. Original paper overview.
3. Methodological architecture.
4. Computational environment.
5. Dataset validation.
6. Experimental methodology.
7. Results for every applicable experimental group.
8. Published versus reproduced comparisons.
9. Bayesian statistical analysis.
10. Runtime analysis.
11. Failure-case analysis.
12. Discrepancies.
13. Reproduction limitations.
14. Final coverage assessment.
15. Scientific conclusions.

Also create a readable HTML report containing the experimental tables and figures where practical.

Do not fill documentation with generic AI-generated content.

Reference actual implementation files, experimental configurations, measured results and saved artifacts.

Keep documentation updated throughout the reproduction.

---

## 28. Failure-Case and Bottleneck Analysis

After completing the original experiments, investigate the actual observed behavior.

Analyze:

- Which graph features are most effective.
- Which features provide little additional value.
- Where cluster-aware active learning underperforms.
- Effects of clean versus dirty datasets.
- Effects of labeling budgets.
- Effects of similarity thresholds.
- Incorrectly removed true matches.
- Incorrectly retained false matches.
- Failure cases in iterative cluster resolution.
- Sensitivity to noisy similarities.
- Active learning computational bottlenecks.
- Graph metric computation bottlenecks.
- Memory consumption.
- Scalability limitations.

Save representative failed cluster repairs.

Where possible, explain these failures using the actual graph structure, feature values, classifier predictions and support-based reassignment decisions.

Distinguish:

- Experimentally observed limitations.
- Limitations acknowledged by the authors.
- Mathematical observations.
- Unverified hypotheses.

Do not propose or implement a new architecture yet.

The purpose of this analysis is to establish evidence for future research novelty.

---

## 29. Project Organization

Use a clean, maintainable repository structure similar to:

```text
GraphCR-Reproduction/
├── original_source/
├── paper/
│   └── graphCR.pdf
├── configs/
│   ├── experiment_manifest.yaml
│   ├── dataset_manifest.yaml
│   └── reproduction.yaml
├── data/
│   ├── raw/
│   ├── graphs/
│   └── ground_truth/
├── scripts/
│   ├── download_datasets.py
│   ├── validate_datasets.py
│   ├── prepare_kaggle.py
│   ├── submit_kaggle.py
│   ├── retrieve_results.py
│   └── generate_report.py
├── notebooks/
│   ├── 00_Reproduction_Overview.ipynb
│   ├── 01_Graph_Metrics.ipynb
│   ├── 02_Active_Learning.ipynb
│   ├── 03_Perfect_Oracle.ipynb
│   ├── 04_Baseline_Comparison.ipynb
│   ├── 05_Robustness_Runtime.ipynb
│   └── 06_Final_Report.ipynb
├── kaggle/
│   ├── kernel_metadata/
│   └── dataset_metadata/
├── docs/
│   ├── PAPER_ANALYSIS.md
│   ├── PAPER_TO_CODE_MAPPING.md
│   ├── DATASET_DOCUMENTATION.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── KAGGLE_EXECUTION_GUIDE.md
│   ├── IMPLEMENTATION_CHANGES.md
│   └── REPRODUCTION_LIMITATIONS.md
├── results/
│   ├── published_reference/
│   ├── raw/
│   ├── aggregated/
│   ├── comparisons/
│   ├── tables/
│   └── figures/
├── reports/
├── checkpoints/
├── logs/
├── tests/
├── run_all.py
├── run_state.json
├── RUN_HANDOFF.md
├── requirements.txt
├── README.md
└── .gitignore
```

Adapt the structure to the original repository.

Do not create unnecessary duplicate implementations or excessive wrapper modules.

Use a simple experiment runner and straightforward configuration files.

Do not commit credentials, large unauthorized datasets or unnecessary generated artifacts to Git.

---

## 30. Reproduction Coverage Dashboard

Maintain a machine-readable experiment coverage report and human-readable summary.

Track:

- Total planned experiments.
- Total required repetitions.
- Completed experiments.
- Validated experiments.
- Running experiments.
- Pending experiments.
- Failed experiments.
- Blocked experiments.
- Explicitly excluded proprietary LLM experiments.
- Generated tables.
- Generated figures.
- Published results reproduced.
- Published results not reproduced.

Create a final coverage matrix mapping every published experimental table and figure to actual output artifacts.

An experiment is complete only when it has executed and its outputs have been saved and validated.

Implementation completion is not experimental completion.

---

## 31. Final Acceptance Criteria

The zero-cost reproduction can be declared complete only when:

- All five dataset configurations have been verified.
- All 13 similarity graphs have been accounted for.
- All recoverable original graph feature combinations have been evaluated.
- Both active learning strategies have been evaluated.
- All original applicable labeling budgets have been evaluated.
- All required repetitions have completed.
- All perfect-oracle experiments have been completed.
- All original competing baseline methods have been evaluated.
- The Bayesian decision matrix has been reproduced.
- All original noise configurations have been evaluated.
- Runtime analysis has completed.
- All applicable experimental tables and figures have been generated.
- Published versus reproduced results have been compared.
- Discrepancies have been investigated.
- All proprietary LLM exclusions have been transparently documented.
- All documentation has been completed.
- The entire reproduction is independently rerunnable.

If any required zero-cost experiment remains blocked or unexecuted, classify the zero-cost reproduction as incomplete.

Do not claim complete reproduction of the entire published paper if proprietary LLM experiments remain excluded.

Once all applicable experiments are verified, freeze the baseline with:

- Original repository commit.
- Reproduction repository commit or tag.
- Dataset checksums.
- Experiment configuration hashes.
- Dependency versions.
- Random seeds.
- Validated results.
- Final reproduction report.

The frozen baseline must support future scientifically controlled comparisons with an improved GraphCR architecture.

---

## 32. Mandatory Final Instructions

Do not respond merely with a conceptual plan.

Create the actual executable reproduction project.

Use the authors' original source code wherever possible.

Do not unnecessarily redesign the implementation.

Do not introduce additional AI models, GNNs, Transformers, FAISS, LLMs or architectural modifications.

Do not reduce datasets, budgets, bootstrap classifier counts or repetitions.

Do not make paid API calls or require paid computational resources.

Do not fabricate results.

Do not repeatedly request approval for routine development decisions.

Prepare the complete project and all applicable experiments upfront.

Submit the long-running Kaggle execution.

Once Kaggle accepts the execution, immediately stop the current Codex turn and return control to me.

Continue only when I notify you of completion or failure.

The ultimate goal is to establish a complete, transparent, professionally documented and scientifically defensible zero-cost GraphCR baseline that can later support genuine methodological research and architectural improvements.