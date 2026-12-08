# Source-adaptive proof scheduling after GraphCR + V1

The expanded-candidate experiment exposed a supervision allocation problem. On WDC the same 1,800-label partition recovered 259 true pairs with 140 discarded-edge queries. Broad ranking recovered 48 or 159 pairs with 200 queries. On C100 0.70 discarded edges offered no valid join, so a fixed discarded-edge priority cannot solve both cases efficiently. This experiment lets paid proof outcomes determine which evidence source gets the next query.

## Architecture

1. Use the original GraphCR + V1 partition at 1,800 labels. Reuse the discarded edges, archived record candidates and fragment-profile proposals. Regenerate the profile proposals from the actual 1,800-label partition in the end-to-end pilots.
2. Deduplicate at the fragment-join level. Put proposals based on discarded edges in one queue. Put attribute proposals with normalized identifier agreement or reciprocal strongest fragment evidence in a second queue. Put other text proposals in a third queue. Discarded edges retain their original similarity ordering. Every queue uses the same settings for all datasets.
3. Rank attribute proposals by relative specificity, breadth of record support, implied pair yield and the cost of a complete proof. Let (q) be the strongest endpoint text cosine, (a) and (b) the strongest other-fragment text cosines at the two endpoints, and (x,y) the fractions of distinct supported records in the two fragments. The evidence score is (e=q\sqrt{q/(q+a)\;q/(q+b)}(1+\sqrt{xy})/2). Rank by (e^4|A||B|/\max(1,k-1)^2), where (k) counts existing positive-oracle components in the proposed union. A large proof costs more labels and creates larger exposure. The squared cost discounts big unverified joins. Initially over-cap proposals wait behind affordable proposals in their stream.
4. After each proposed join, update that queue's smoothed completion rate ( (1+\text{completed paid proofs})/(2+\text{labels spent}) ). Select the highest-rate nonempty queue for the next proposal. A proof attempt that reaches a non-match costs labels and earns no credit. A zero-cost decision earns no credit because it provides no new evidence of query yield. The matched balanced control uses the same queues and gives priority to whichever has spent the fewest labels.
5. Delegate every acceptance to the unchanged direct verifier. It rechecks cost and contradictions against the current partition and accepts only if the union is connected by positive oracle answers. The limit is 20 new labels per join and 200 for verification. Under the perfect-oracle assumption, accepted joins add only true pairs relative to the 1,800-label incumbent.

The scheduler estimates paid **proofs per label** as an online ordering statistic. Its rate is not a calibrated probability. It can prefer several small successful proofs over a rare, high-exposure proof. The queue membership and order within each queue are fixed before acquiring verification labels, so the policy cannot create new candidates or guarantee discovery of every fully provable join. Greedy choice can also starve a useful source after early rejected proposals. These limitations are part of the experiment.

Progressive ER already studies scheduling candidate comparisons, and online ER already uses oracle answers and transitivity. The contribution tested here is the use of completed, whole-fragment proofs to allocate labels among evidence sources downstream of GraphCR. The balanced control isolates that allocation decision from the new within-queue ranking. [Progressive Entity Resolution](https://arxiv.org/abs/2503.08298), [Online Entity Resolution Using an Oracle](https://www.vldb.org/pvldb/vol9/p384-firmani.pdf), [Entity Resolution via Batched Oracle Queries](https://arxiv.org/abs/2606.24407).

## Reproduce

From the GraphCR-Reproduction root in PowerShell:

```powershell
$py = '.\.venv-local\Scripts\python.exe'
$experiment = 'research/budgeted_verification/adaptive'
& $py "$experiment/test_scheduler.py" -v
& $py "$experiment/evaluate.py" diagnostic dexter_c100_0.7_31
& $py "$experiment/evaluate.py" pilot dexter_c100_0.7_31
& $py "$experiment/evaluate.py" summarize
```

The diagnostic command runs one of the 13 frozen seed-31 configurations. It uses an incumbent learned with 2,000 labels but exposes only the first 1,800 purchased labels to the verifier. This isolates query policy while retaining the full-budget partition, so it does not measure net budget reallocation. The pilot command requires an existing compatible 1,800-label checkpoint. It independently checks the final pair sets and traverses the paid positive proof for each accepted join. Summarization expects all 13 diagnostic files.

## Measured results

All 13 conditional diagnostics finished on the five dataset variants. The balanced and adaptive policies each spent 2,600 verification answers across the 13 graphs. Each graph had its own 200-label cap. Three scheduler tests and six original verifier tests passed.

| Comparison on the frozen seed-31 partitions | True pairs recovered | Mean conditional F1 gain |
|---|---:|---:|
| Balanced allocation over identical queues | 1,018 | +0.2358 pp |
| Adaptive allocation | 1,150 | +0.3460 pp |
| Previous expanded archived-bank ranking | 3,437 | +0.3639 pp |
| Previous expanded fragment-bank ranking | 3,290 | +0.3880 pp |

The adaptive control comparison was 4 wins, 6 ties and 3 losses. All three losses were on Dexter C0, where balanced recovered 343 pairs and adaptive recovered 188. Adaptive recovered 686 MusicBrainz pairs and 263 WDC pairs, compared with 527 and 135 under balanced allocation. Both policies recovered 13 C50 pairs and zero C100 pairs. The previous expanded-bank rows have different within-bank ordering and candidate composition, so their comparison tests the full alternatives and cannot isolate any single ranking feature.

| End-to-end pilot | Full-budget V1 | 1,800-label V1 | Adaptive F1 | Verification answers | Added true pairs | Added false pairs versus 1,800 |
|---|---:|---:|---:|---:|---:|---:|
| WDC | 98.0400% | 98.0072% | 99.7302% | 200 | 263 | 0 |
| Dexter C100 0.70 | 92.2810% | 92.2021% | 92.2021% | 200 | 0 | 0 |

The WDC gain was +1.6902 pp over full-budget V1 and +0.0257 pp over discarded-edge verification, which spent 140 labels. Adaptive used exactly 140 answers for discarded edges on WDC and spent the other 60 on attribute proposals. The WDC reconstructed-input and upstream supervision caveats still apply. For C100, the prior fragment ranking recovered 29 pairs within the same 200-label budget and reached 92.3062% F1. Both new policies rejected every paid C100 attempt. This controlled result implicates the new within-queue ordering or source definitions as well as the limited discriminative evidence. Changing allocation alone could not repair that ordering.

**Decision. Retain frozen V1.** The scheduling mechanism makes a useful difference on selected configurations, but it fails to improve the strongest prior conditional result and regresses on the C100 pilot. Conditional results use development seed 31. They exclude the cost of reducing training supervision. The 13 diagnostics took about 269 summed local worker seconds. No GraphCR retraining, cloud execution or additional campaign was required.

[Complete metrics and pilot proof audit](results/summary.json).
