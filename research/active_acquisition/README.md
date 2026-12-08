# Partition-aware active learning for GraphCR

This experiment changes GraphCR's query selection. It compares the configured original selector with a selector that estimates how a queried label could change the repaired partition. Both arms share the same input graph, computed graph features, seed, warm start, bootstrap committee size, batch size, perfect oracle, and downstream 2,000-label cap. Both train GraphCR's original Random Forest and run the existing V1 refinement for the final paired comparison.

Each round shortlists up to twice the batch size by bootstrap disagreement. For each shortlisted edge with nonzero disagreement, the selector calls GraphCR's support-based repair twice on that edge's filtered component. The two calls use opposite hypothetical labels for the edge and the current committee majority on all other edges. A contingency count measures how many pairwise co-membership decisions differ, including pairs with no direct edge. The score is bootstrap disagreement times one plus the natural logarithm of one plus the changed-pair count. Ties favor higher disagreement and then original pool order. The selector only sees graph features, component structure, and training answers already supplied by the budgeted learner.

The changed-pair count measures sensitivity of the provisional repair. The measured outcome is final pairwise precision, recall and F1 after learning from actual oracle answers. The original arm uses each graph's configured selector, including the combined bootstrap selector where applicable. Attribution specifically to the changed-pair multiplier would require a further comparison against the same shortlist ranked by disagreement alone.

List the available jobs or run one complete configuration from PowerShell at the project root.

```powershell
.venv/Scripts/python.exe -B research/active_acquisition/experiment.py
.venv/Scripts/python.exe -B research/active_acquisition/experiment.py --job musicbrainz_0.35_31
```

Run all 13 graphs for a seed with `--all`. Add `--seed 41` to select a different seed. These commands train both acquisition arms. The output defaults to `research/active_acquisition/runs` and supports resuming completed arms. Each job saves the warm start, oracle ledgers, treatment query scores, memberships, per-arm metrics, and a paired comparison for GraphCR and GraphCR plus V1. This is a known-benchmark comparison. The WDC graph retains its previously documented upstream supervision caveat.

