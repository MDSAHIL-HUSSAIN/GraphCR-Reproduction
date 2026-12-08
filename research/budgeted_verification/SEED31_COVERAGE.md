# Seed-31 coverage of discarded graph edges

The coverage pass verified all 13 frozen Version 1.0 partitions and benchmark graph hashes. It used the frozen 2,000-label incumbent to measure headroom before retraining at 1,800 labels. It made zero oracle queries. Counts are pair observations summed across thresholds.

| Dataset | True pairs between directly linked fragments | Optimistic additional true pairs within candidate-connected blocks | Missed pairs across filtered components within raw graph components | Missed pairs across raw graph components |
|---|---:|---:|---:|---:|
| Dexter C0 | 15,929 | 17,930 | 16,190 | 128,350 |
| Dexter C50 | 9 | 9 | 9 | 12,088 |
| Dexter C100 | 0 | 0 | 0 | 4,799 |
| MusicBrainz | 6 | 6 | 33 | 11,431 |
| WDC | 259 | 259 | 259 | 41 |
| Total | 16,203 | 18,204 | 16,491 | 156,709 |

Directly linked fragment pairs account for 16,203 of the 173,200 missed cross-filtered-component pairs. The optimistic candidate-connected ceiling is higher because chains can also link fragments within a filtered component. It ignores the label budget, impure incumbent fragments, negative evidence and static proposal order. If all 18,204 pairs could be added to the frozen partitions without introducing false positives, the unweighted mean F1 across the 13 graphs would increase by about 0.3483 percentage points. This is an upper bound for the configured candidates on the frozen 2,000-label seed-31 partitions. It does not estimate the 1,800-label arm's performance or pay for any accuracy lost by reducing training supervision.

The discarded-edge bank is concentrated in Dexter C0 and has little headroom for a benchmark-wide improvement. The 156,709 observations disconnected in the raw graph require additional candidate discovery. The WDC graph retains its reconstructed-input, upstream supervision and gold-conditioned eligibility caveats.

## End-to-end pilots

| Configuration | Frozen V1 F1 at 2,000 | V1 F1 at 1,800 | After verification | Gain over frozen V1 | Verification labels | Added TP | Added FP versus 1,800-label V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dexter C100 0.70 | 92.2810% | 92.2021% | 92.2021% | −0.0789 pp | 4 | 0 | 0 |
| WDC fixed graph | 98.0400% | 98.0072% | 99.7044% | +1.6645 pp | 140 | 259 | 0 |

The WDC verifier accepted 33 joins. The final WDC partition contains the two false-positive pairs already present in the 1,800-label partition. The 2,000-label comparator had zero false positives. Dexter C100 spent four answers on non-matches without accepting a join. Both runs passed replay and metric audits. These pilots validate integration and illustrate distinct outcomes on known configurations. They cannot establish the mean effect across the benchmark.
