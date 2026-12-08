# GraphCR-anchored probabilistic partition refinement

The new path evaluates three decisions for each full graph on the same GraphCR classifier and perfect-oracle ledger.

| Arm | Decision |
|---|---|
| GraphCR | The filtered graph and original support-based repair |
| Single-model refinement | Multiway proposals accepted by expected paired micro-F1 gain under the central evidence model |
| Robust refinement | The same proposals and truth draws, accepted only if expected paired micro-F1 gain exceeds the configured margin under every evidence model |

The adapter calls the vendored features, feature-vector deduplication, bootstrap selectors, Random Forest training, and original support repair. It exposes representative pair IDs and queries the oracle only after choosing rows. Initialization retries and cached pairs are accounted for against a single 2,000-answer cap. The adapter counts queries the original implementation can make while discarding a single-class warm start. This can reduce the available final-round training labels. It also falls back to the original Random Forest family when a five-fold search is undefined for a small pool. Therefore compare the refined arms against their paired incumbent first. Historical baseline values are context.

## Evidence and decision

One region is one original GraphCR filtered component. Singletons have a fixed partition. Positive oracle answers link records, and negative answers rule out their co-membership in candidate truths. Queried edges enter as constraints. Other observed edge scores enter as centered clipped log odds, tempered by endpoint degree. The score of a partition is the sum of its within-group observed evidence minus a log-factorial size penalty. The three fixed models vary the score center, weight and size penalty. These are development hypotheses. The resulting discrete weights on the candidate bank do not have validated posterior calibration.

For small regions the search enumerates feasible partitions. Larger regions use repeated signed searches from a fine partition and a label-consistent version of the incumbent. The search can propose a full multiway replacement. Proposed clusters require an observed path within the cluster. Unobserved pairs contribute no edge score and acquire co-membership through the competing partitions. The original GraphCR output remains available as a decision even if the oracle constraints rule it out as a possible truth. Reconsidered regions include those with direct contradictions and those whose alternative partitions carry appreciable model weight.

For decision `C` and incumbent `B`, score both against the same truth partition `Z` as

```
F1(C, Z) - F1(B, Z)
    = (2 * (TP(C, Z) - TP(B, Z)) - F1(B, Z) * (P(C) - P(B)))
      / (P(C) + P(Z))
```

Sparse contingency counts supply all pair totals. Truth draws combine every filtered component, including unchanged ones. The expected-utility model assigns no match mass to pairs across filtered components because those pairs are outside the modeled truth support. The final ground-truth evaluation still counts them as errors when appropriate. Per-model gain estimates reflect a finite bank and a finite sample. Their minimum is a sensitivity criterion, not a confidence interval. Accepted replacements update the pooled counts before the next comparison. The original decision can be restored on a later sweep when its paired gain is favorable.

This first implementation keeps acquisition identical between the paired arms and makes **zero refinement oracle calls**. A later test of decision-aware acquisition would need to reserve labels within the shared cap and have its own matched control. The already-inspected graphs are development data. Conclusions about generalization need separate validation.

## Run commands

From the GraphCR-Reproduction directory, print and inspect the plan without running experiments.

```powershell
.\.venv-local\Scripts\python.exe research/run_partition_refinement.py
```

When a development run is authorized, specify a known ID or pass the explicit full-run flag.

```powershell
.\.venv-local\Scripts\python.exe research/run_partition_refinement.py --job wdc_-1_31
.\.venv-local\Scripts\python.exe research/run_partition_refinement.py --all
```

The runner verifies every input checksum, uses one worker and one numerical thread, and stores manifest, logs, arm results, memberships, decision logs and the oracle ledger in `research/refinement_runs/`. Completed pairs are reused when identities match. A changed implementation requires a new output subdirectory under `research/`. Input data, baseline results, and v0.1.0 artifacts remain in their original locations. Full-graph runtime and F1 have not been measured for this revision.

## Targeted checks

```powershell
$env:PYTHONPATH = 'research'
.\.venv-local\Scripts\python.exe -m unittest discover -s research/tests -v
```
