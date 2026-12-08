# Frozen V1 component ablation study

All 39 repeated-seed graph-and-seed jobs passed archive linkage and output checksum checks. The 156 new partitions were independently rescored. The paired comparators use the same frozen classifiers, regions and 2,000 downstream oracle labels. Additional queries were zero.

| Arm | Mean F1 | Gain vs GraphCR (pp) | Gain vs robust V1 (pp) | Worst vs V1 (pp) | W/T/L vs V1 |
|---|---:|---:|---:|---:|---:|
| A0 Original GraphCR | 90.0157% | +0.0000 | -1.0385 | -4.1242 | 0/0/39 |
| A1 Frozen robust V1 | 91.0542% | +1.0385 | +0.0000 | -0.0000 | 0/39/0 |
| A2 Frozen single-model V1 | 91.0534% | +1.0377 | -0.0008 | -0.3845 | 17/4/18 |
| A3 Expected pairwise agreement objective | 91.0492% | +1.0335 | -0.0050 | -0.0673 | 7/20/12 |
| A4 Simple local partition proposals | 90.6619% | +0.6463 | -0.3922 | -4.0150 | 1/9/29 |
| A5 Mean-model acceptance gate | 91.0573% | +1.0416 | +0.0031 | -0.3880 | 16/8/15 |
| A6 Size-stratified random region screening | 91.0494% | +1.0338 | -0.0048 | -0.0469 | 4/11/24 |

## Interpretation

A3 measures the effect of replacing the paired F1 objective with expected pairwise agreement. A4 varies the proposal bank while preserving archived simulated truths and caps proposal counts by frozen bank size. A5 holds the worst-model ranking fixed and relaxes its acceptance gate. A6 uses deterministic random selection matched within size and bank strata. Candidate counts can differ due to early termination.

All means are unweighted over related configurations and seeds. The three repeated seeds and graph thresholds do not constitute independent corpora. WDC is a fixed reconstructed input with 1,000 upstream labels and gold-conditioned eligibility.

The 13 seed-31 archives contain outcomes and ledgers but omit the original probabilities and refinement regions. The 52 matched seed-31 ablation evaluations therefore remain unavailable.

See the [prespecified controls](../v1_validation/ablation.md), [per-job results](V1_COMPLETE_ABLATION_STUDY.csv), and [search and operation audits](V1_COMPLETE_ABLATION_STUDY.json). Stage times describe cached replay. Peak RAM is per graph job.

## Main finding

The frozen proposal generator had the largest measured effect. The simpler bank lost 0.3922 percentage points on average against robust V1, lost 29 of the 39 pairings and regressed by up to 4.0150 points. This occurred despite similar realized candidate counts (141,648 versus 143,230). It is evidence for the frozen proposal bank versus this particular matched local baseline.

The objective and region selector each changed mean F1 by under 0.005 points. Single-model scoring differed by less than 0.001 points on average, with a worst individual regression of 0.3845 points versus robust V1. The mean-model gate was 0.0031 points higher on average and regressed by up to 0.3880 points. These results support retaining frozen V1 and do not establish a meaningful mean-F1 advantage for robust scoring or the conservative gate.
