# GraphCR V2 scientific validation

**Campaign status** feasibility_failed. Independently scored recovery arms: 0 of 52 development and 0 of 156 frozen repeated-seed arms.

## Feasibility decision

The eligible proposal pool averaged **22.30%** added-pair precision across 13 graphs against the **50%** feasibility gate. Grouped cross-validation averaged 0.261 AP above positive prevalence on the purchased ledger. That population consisted entirely of retained edges. Cross-component verifier scores transferred poorly on Dexter and WDC.

The optimistic upper bound averaged **+4.67 pp** over V1 with perfect selection of eligible true pairs and zero new false positives. It relaxes partition compatibility.

| Graph | GraphCR F1 | V1 F1 | Retrieval coverage | Eligible pool precision | Score ≥0.9 pair precision | Optimistic gain | Local worker s |
|---|---:|---:|---:|---:|---:|---:|---:|
| dexter_c0_0.3_31 | 90.268% | 91.164% | 27.41% | 3.46% | 34.14% | +2.43 pp | 46.1 |
| dexter_c0_0.5_31 | 90.212% | 91.059% | 28.35% | 7.69% | 45.06% | +2.22 pp | 45.7 |
| dexter_c0_0.7_31 | 90.528% | 90.866% | 30.13% | 4.24% | 37.65% | +6.88 pp | 45.7 |
| dexter_c50_0.3_31 | 91.110% | 92.657% | 22.10% | 4.01% | 2.73% | +1.15 pp | 17.1 |
| dexter_c50_0.5_31 | 91.778% | 93.265% | 23.08% | 3.77% | 2.60% | +1.21 pp | 18.1 |
| dexter_c50_0.7_31 | 91.595% | 92.331% | 29.88% | 3.56% | 5.65% | +2.35 pp | 16.5 |
| dexter_c100_0.3_31 | 92.559% | 93.669% | 31.06% | 1.56% | 2.70% | +1.13 pp | 11.6 |
| dexter_c100_0.5_31 | 93.345% | 94.062% | 31.67% | 1.54% | 3.21% | +1.22 pp | 11.6 |
| dexter_c100_0.7_31 | 91.611% | 92.281% | 38.55% | 2.24% | 8.81% | +3.05 pp | 11.1 |
| musicbrainz_0.35_31 | 85.945% | 87.275% | 95.63% | 84.03% | 96.95% | +8.87 pp | 18.7 |
| musicbrainz_0.4_31 | 84.900% | 85.717% | 96.47% | 86.94% | 97.83% | +11.99 pp | 18.3 |
| musicbrainz_0.45_31 | 80.722% | 82.176% | 97.25% | 86.74% | 97.71% | +16.35 pp | 18.0 |
| wdc_-1_31 | 97.876% | 98.040% | 94.33% | 0.18% | 0.18% | +1.88 pp | 0.3 |

The precision denominator counts every relationship implied by eligible original fragment pairs. Proposals may compete with each other, so pool precision is a verifier diagnostic. The ≥0.9 column is a descriptive evidence bin. The merge thresholds stayed fixed.

## Failure analysis

- MusicBrainz had strong retrieval and verifier transfer. Dexter recovered fewer candidates. Its low precision even at high evidence scores identifies a verifier problem in addition to retrieval loss.
- WDC retrieved most missed cross-component pairs, yet high scores had low precision. Its ledger contained 1,948 positive examples out of 2,000. WDC also uses 1,000 upstream supervision labels and gold-conditioned eligibility in the reconstructed input.
- Dexter C0 reached the three-million implied-pair budget at all three thresholds. The ceiling is conditioned on this static evidence bank. Candidate source attribution is descriptive because sources overlap.

## Method and fairness

Frozen V1 fragments → static top-16 attribute retrieval and discarded edges → ledger-trained verifier → full implied-pair evidence → iterative recovery → independent partition audit.

The four arms share each input, 2,000-label ledger, verifier, candidate bank, non-match constraints and pair-exposure limits. The plain average-linkage arm omits the consistency gate. For a merge with exposure M and summed evidence E, signed utility uses 2E−M and the proposed ordering uses (2E−M)/(2P+M). P is current predicted pair count. Unknown comparisons contribute zero evidence. The strict 0.5 fragment gate makes positive utility redundant, so normalization can affect ordering only. A lazy upper-bound heap refreshes changing priorities before selecting each merge.

Seed 31 is development. Seeds 41, 59 and 71 would be frozen repeated-seed validation on already inspected benchmarks. Raw attributes and new candidate retrieval expand the paper's repair task. The feasibility CSV labels the Figure 7 estimates from the earlier vector digitization. The paired V1 comparison remains the measure of V2's incremental contribution.

## Runtime and provenance

Feasibility used 278.7 summed local worker seconds, 530.5 MiB peak resident memory per worker, and 184.2 MiB of reusable evidence caches. Frozen graphs and partitions matched the release hashes. Baseline TP, FP and FN were independently recomputed. Gold was isolated to diagnostics after evidence construction. Zero new oracle answers were acquired.

## Scientific verdict

**Verified:** The fixed verifier failed the 13-graph feasibility gate. **Unsupported:** A V2 F1 gain, empirical prevention of over-merging, and value from normalization. Retain Version 1.0 pending better cross-component evidence. The VM stayed stopped and all 208 downstream partition evaluations were gated.

[Feasibility CSV](GRAPHCR_V2_FEASIBILITY.csv) · [Detailed scope and evidence audit](../v2/development/feasibility_summary.json) · [Recovery results](../v2/development/results.json)
