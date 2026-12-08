# Impact GraphCR initial evaluation

**Decision.** The initial full-dataset run does not support an F1 improvement over GraphCR. Impact GraphCR v0.1.0 fell below the published reference in 12 of 13 configurations by more than the approximate 0.01 digitization tolerance. Its sole apparent win, WDC, returned exactly the original connected-component partition and scored below the available matched local reproduction.

## Validation

All 13 jobs used the unchanged initial manifest, full graphs, seed 31, no injected noise, and a perfect oracle. The independent validator reread the inputs, verified the graph checksums, checked partition coverage and component membership, recomputed true positives, false positives, false negatives, precision, recall and micro-F1 from the partitions, and checked every logged oracle answer against the original ground truth. All thirteen metric records matched the recomputation. No duplicate or over-budget oracle queries were recorded. WDC used 1,235 unique questions and every other configuration used 2,000.

| Dataset | Threshold | Published F1 (approx.) | Reproduced F1 | Impact F1 | Absolute delta vs. published | Worker seconds |
|---|---:|---:|---:|---:|---:|---:|
| Dexter C0 | 0.30 | .89 | | .8231 | −.0669 | 50.51 |
| Dexter C0 | 0.50 | .90 | | .8291 | −.0709 | 19.78 |
| Dexter C0 | 0.70 | .89 | | .8365 | −.0535 | 17.67 |
| Dexter C50 | 0.30 | .92 | | .8539 | −.0661 | 4.82 |
| Dexter C50 | 0.50 | .91 | | .8682 | −.0418 | 4.63 |
| Dexter C50 | 0.70 | .92 | | .8805 | −.0395 | 4.34 |
| Dexter C100 | 0.30 | .91 | | .7693 | −.1407 | 4.32 |
| Dexter C100 | 0.50 | .93 | | .8036 | −.1264 | 4.09 |
| Dexter C100 | 0.70 | .92 | | .8631 | −.0569 | 3.67 |
| MusicBrainz | 0.35 | .86 | | .0385 | −.8215 | 6.25 |
| MusicBrainz | 0.40 | .85 | | .6269 | −.2231 | 4.12 |
| MusicBrainz | 0.45 | .81 | | .7165 | −.0935 | 4.67 |
| WDC | Original | .91 | .9790 | .9734 | +.0634 | 2.77 |

The unweighted mean of the 13 graph-level micro-F1 values was **0.7602** for Impact GraphCR and approximately **0.8938** for published GraphCR, a gap of **−0.1336**. Excluding MusicBrainz 0.35 as a sensitivity check still gives a mean gap of **−0.0763**. All 13 graphs are included in the primary result. Each graph-level measurement is pairwise micro-F1. Averaging those measurements gives each configuration equal weight.

See the [comparison CSV](../results/comparisons/initial_evaluation.csv) for relative percentage changes, precision and recall, all pair counts, timings, memory, query counts, and initialization diagnostics. The [figure](../results/figures/initial_f1_precision_recall.png) displays score differences and precision/recall. The [validation JSON](../results/comparisons/initial_validation.json) preserves the recomputation. The execution log reports 131.63 seconds of summed worker time. There was no controlled same-hardware speed comparison.

Published values are digitized from Figure 7. Their tolerance covers plot extraction and rounding. It does not represent run-to-run variability. The locally available WDC comparator matched the input checksum, seed, labeling cap, noise level, perfect oracle and audited GraphCR configuration. It used GraphCR's original query protocol. Other rows lacked such a matched shard in the available Windows copies. The single seed, different question eligibility, and the documented MusicBrainz cross-platform discrepancy limit comparative claims. No additional runs or cloud-state changes were needed for this analysis.
