# Frozen V1 hyperparameter sensitivity

## Prespecified design and scope

The [machine-readable protocol](../v1_validation/sensitivity_protocol.json) specifies one-factor perturbations of the [frozen configuration](../configs/partition_refinement.json). Each replay uses the same graph, original GraphCR incumbent, observed edge probabilities, and 2,000-label ledger as frozen V1. No classifier fits or additional oracle queries are involved. The runner independently scores the saved output after freezing the partition. WDC uses the original reconstructed input with 1,000 upstream query labels and gold-conditioned eligibility.

| Parameter | Frozen | Lower setting | Higher setting |
|---|---|---|---|
| Posterior draws per model | 96 | 48 | 144 |
| Exact enumeration cutoff in must-link blocks | 5 | 4 | 6 |
| Sparse local-search restarts per model | 3 | 2 | 4 |
| Global coordinate sweeps | 2 | 1 | 3 |
| Minimum accepted paired F1 gain | 0.000001 | 0 | 0.0001 |
| Evidence log-odds centers | 0.48, 0.50, 0.52 | Shift each by −0.02 | Shift each by +0.02 |
| Evidence strengths | 0.85, 1.00, 1.15 | Scale each by 0.75 | Scale each by 1.25 |
| Cluster-size penalties | 0.04, 0.08, 0.12 | Scale each by 0.75 | Scale each by 1.25 |

The probability clipping endpoints 0.01 and 0.99, signed-log-odds cap 4, incident degree exponent 0.25, restart perturbation SD 0.20, local move tolerance \(10^{-10}\), local search pass cap 8, and incumbent model-weight screen 0.80 are embedded in the frozen implementation. They are recorded as fixed methodological constants here. Screening is separately investigated by the matched region-selection ablation. The evidence scenario count and robust minimum reduction stay fixed. Execution thread limits, runtime memory scheduling, and artifact compression are execution settings, independent of the hypothesis. The 2,000-label cap fixes the supervision protocol.

Changing the number of draws or candidate search changes the calls made to the seeded generator. Subsequent regions can therefore receive different Monte Carlo samples even when their local input is unchanged. This is part of the frozen implementation's response to those perturbations.

## Exact historical replay availability

The 13 seed-31 artifacts contain cluster memberships and labels, but lack the fitted GraphCR models, regional score inputs and original draws. A fresh classifier fit on the same labels cannot establish identity of the frozen edge probabilities. All 208 nominal seed-31 sensitivity trials are blocked for an exact paired experiment. Recovery would require the original missing regional score inputs or an independently demonstrated exact reconstruction. Seed 31 retains its original role as development.

The 39 cached later-seed jobs retain exact input bundles. Since a seed-31 impact ranking is unavailable, the protocol's prespecified fallback evaluates the exact enumeration boundary and evidence strength, two perturbations each, across all 39 bundles. This yields 156 exact downstream stress tests if executed. It leaves the remaining families without matched experimental bounds. For the fallback, report the two tested families as prespecified stress tests. No empirical claim that these are the most influential families is justified.

## Implementation check

A correctness run of the higher exact cutoff (six blocks) on WDC seed 41 independently reproduced an F1 of 98.0200%. One configuration is a pipeline check. It provides no cross-configuration sensitivity or stability evidence.

The [runner](../v1_validation/sensitivity.py) produces paired CSV and JSON summaries and verifies partition membership and the partition digest for each row. Outcome signs use integer pair counts. The unweighted means and worst regressions are configuration-level descriptive summaries. Multiple thresholds and repeated seeds share the same corpora.
