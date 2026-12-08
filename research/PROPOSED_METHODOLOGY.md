# Impact GraphCR 0.1.0

```mermaid
flowchart LR
    A[Full input components] --> B[Core edges and original recovery edges]
    B --> C[Budgeted pilot labels and calibrated edge probabilities]
    C --> D[Sparse probabilities for observed and missing pairs]
    B --> E[Core partition and candidate repairs]
    D --> F[Rank uncertain F1 changes]
    E --> F
    F --> G[Sample cross-cut pairs and correct match counts]
    G --> H[Apply non-overlapping splits, merges and moves]
    H --> E
    H --> I[Final partition and full pairwise evaluation]
```

For each observed edge, estimate `p(u,v)` with a 64-tree single-thread Random Forest using a uniformly sampled pilot of up to 600 edges. Calibrate using out-of-bag logistic calibration when both classes have enough observations. Inputs include similarity, endpoint degree and weighted-degree summaries, source-relative similarity margins, mutual source-top status, same-source status, bridge indicator, density, component size, and top-12-neighbor Jaccard. The original source-top rule defines the core. The recovery graph keeps every observed edge. A second pilot uses 200 uniform missing-pair draws with replacement across original components. Cached duplicates count once. The Jeffreys-smoothed mean of these draws supplies a fixed missing-pair score `p0`.

For a cross-cut population `C = A × B`, write

```
model_mass(C) = |A||B| p0 + sum_observed_cross_edges(p(u,v) - p0)
audited_mass(C) = model_mass(C) + |A||B| mean_sample(y(u,v) - p(u,v))
```

A move has an added and a removed cut. Samples within each audited cut are simple random samples without replacement, with up to 12 probes per cut. Every distinct pair labeled by either pilot or repair counts against the same cap of 2,000. Predictions are frozen before the repair audits. For a fixed cut before drawing that audit, the untruncated correction is design-unbiased for its true count. A realized estimate can leave the feasible count interval. These estimates are used for decisions, and do not yield post-selection confidence intervals.

For current model-estimated TP `t`, predicted positive count `P` and total within-component match mass `M`, the surrogate is `2t/(P+M)`. A candidate improves this surrogate with fixed estimates when `deltaTP - t/(P+M) * deltaP > 0`. The acquisition score multiplies the uncertainty of the cross-pair rate by the affected pair count, and discounts candidates far from the decision boundary. The variance proxy is a ranking heuristic. At acceptance, an audit can override the model's estimated local gain. Global running counts still use the coherent frozen probability model, so audited moves do not guarantee monotonic improvement of that model's objective. The method stops after three sweeps or when a sweep has neither audits nor moves.

1. Read and verify all original input graph files. Build one starting cluster per core component and keep isolated original records.
2. Fit the frozen pilot evidence and calculate the initial micro-F1 decision boundary.
3. For each sweep, propose merges connected by original edges, splits using graph connectivity at fixed confidence levels or single-record removals, and reassignments to neighboring groups.
4. Rank candidates by proximity to the boundary scaled by uncertainty and the number of changed pairs. Reserve a share of the remaining label budget for each sweep. Audit top-ranked eligible cuts. Apply beneficial non-overlapping operations in descending estimated gain.
5. Return every original record in exactly one cluster. Evaluate all true pairs, including those crossing different original input components.

Base storage is sparse in nodes and observed edges, plus candidate metadata and feature rows. Candidate search has a bounded number of confidence levels and scans edges to aggregate cross-group totals. The exact dense non-edge sampling fallback can cost quadratic time in a nearly complete sampled component. Scikit-learn prediction is batched. There is no persistent feature cache for this initial design because the reader and structural features each execute once per job. Completed outcomes are reused only when their full configuration and implementation identities match.

The first full evaluation is exploratory. Each of 13 full graph configurations has seed 31, no injected noise, a perfect oracle and a cap of 2,000 queries. Freeze settings before confirmed runs. Compare the outcome with published Figure 7 as a preliminary reference. Preserve all negative results and the existing MusicBrainz cross-platform discrepancy in `../CLOUD_RUN_HANDOFF.md`. The design is bounded to the original input components, so it cannot repair genuine duplicates originally disconnected from one another. It also uses a single global missing-edge prior per graph and a bounded search, both of which can fail.
