# GraphCR V2.1 controlled verifier evaluation

**Continuation decision** no-go. All 39 seed‑31 verifier-arm partitions were independently scored on 13 complete configurations. All three arms used the same static retrieval anchors, verification windows, frozen V1 fragments, purchased ledger and unchanged F1-aware recovery. These are development results on known benchmarks.

A reuses the original scores. B changes field-name canonicalization only. C adds typed catalogue comparisons and zero-evidence abstention on products, and explicitly retains the native structured MusicBrainz verifier. Native MusicBrainz features use only title, artist, album, track number and duration. V2 checked the raw vertex hashes against the official vendored dataset. The saved A replay memberships reproduced the previous MusicBrainz scores. Identical results reused the same memberships.

| Arm | Macro graph F1 | Gain vs V1 |
|---|---:|---:|
| V1 | 91.1201% | — |
| A | 76.4636% | -14.6565 pp |
| B | 76.3779% | -14.7422 pp |
| C | 93.4282% | +2.3082 pp |

| Dataset | A gain | B gain | C gain |
|---|---:|---:|---:|
| dexter_c0 | -17.4591 pp | -17.4840 pp | +0.2516 pp |
| dexter_c100 | -22.3472 pp | -22.3996 pp | -0.0292 pp |
| dexter_c50 | -11.2710 pp | -11.5610 pp | -0.0100 pp |
| musicbrainz | +11.0682 pp | +11.0682 pp | +11.0682 pp |
| wdc | -70.5069 pp | -70.5196 pp | -3.8357 pp |

## Per-graph results

| Graph | V1 F1 | A F1 | B F1 | C F1 | Added TP C | Added FP C | C support |
|---|---:|---:|---:|---:|---:|---:|---:|
| dexter_c0_0.3_31 | 91.164% | 75.699% | 75.657% | 91.352% | 1,659 | 546 | 0.16% |
| dexter_c0_0.5_31 | 91.059% | 82.872% | 82.879% | 91.229% | 1,529 | 518 | 0.17% |
| dexter_c0_0.7_31 | 90.866% | 62.141% | 62.101% | 91.262% | 3,049 | 645 | 0.26% |
| dexter_c50_0.3_31 | 92.657% | 83.975% | 83.950% | 92.650% | 3 | 9 | 0.01% |
| dexter_c50_0.5_31 | 93.265% | 82.753% | 82.316% | 93.254% | 3 | 12 | 0.00% |
| dexter_c50_0.7_31 | 92.331% | 77.712% | 77.304% | 92.319% | 5 | 15 | 0.01% |
| dexter_c100_0.3_31 | 93.669% | 74.086% | 74.344% | 93.639% | 0 | 10 | 0.01% |
| dexter_c100_0.5_31 | 94.062% | 73.400% | 73.252% | 94.031% | 0 | 10 | 0.00% |
| dexter_c100_0.7_31 | 92.281% | 65.484% | 65.217% | 92.254% | 2 | 11 | 0.01% |
| musicbrainz_0.35_31 | 87.275% | 94.929% | 94.929% | 94.929% | 2,488 | 365 | 100.00% |
| musicbrainz_0.4_31 | 85.717% | 96.399% | 96.399% | 96.399% | 3,352 | 400 | 100.00% |
| musicbrainz_0.45_31 | 82.176% | 97.045% | 97.045% | 97.045% | 4,431 | 445 | 100.00% |
| wdc_-1_31 | 98.040% | 27.533% | 27.520% | 94.204% | 169 | 813 | 0.87% |

## Continuation criteria

C's product-only mean gain was -0.3198 pp, across 1 improving product variants. Its worst graph delta was -3.8357 pp. Mean MusicBrainz change relative to A was +0.0000 pp. The largest recovered cluster had 92 records, and 0 merges met the preregistered harmful high-exposure definition.

- Pass · mean gain
- Fail · product gain
- Fail · product coverage
- Fail · minimum graph gain
- Pass · music noninferiority
- Pass · exposure risk

## Scope and limitations

Support is measured relative to the selected purchased ledger and catalogue anchors. This is an abstention heuristic. The model's retained scores are not calibrated probabilities on disconnected pairs. The JSON separates discarded-edge, same-raw-component and disconnected evidence. It also records what abstention suppressed at record-pair and initially eligible fragment-pair levels. Suppressed positive scores are not equivalent to avoided accepted merges. Pair precision can be undefined for empty pools.

Source fields, exact candidate IDs and candidate exposure budgets were held fixed for the verifier comparison. The confirmed WDC lowercase-key bug was repaired in B and C. WDC uses the fixed reconstructed input and 1,000 upstream supervised labels, with gold-conditioned input eligibility. All arms share 2,000 downstream purchased labels and no new oracle queries. Raw attributes extend the original paper's task.

The experiment used 453.2 summed worker seconds and at most 567.6 MiB peak resident memory per worker. It did not retrain GraphCR or V1. The tested verifier change alone cannot demonstrate that F1 normalization outperforms signed utility, fragment consistency or average linkage. The earlier failed feasibility gate remains archived.

[Per-graph metrics CSV](GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.csv) · [Evidence, overlap and recovery curves](GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.json)

## Post-hoc failure attribution and research decision

- **Schema fix alone failed.** WDC recovered all three raw fields in the permitted projection for 5,534 records. Compared with A, schema-only B added five true WDC pairs and 57 extra false pairs. Its WDC F1 was 27.52%, compared with 27.53% for A and 98.04% for frozen V1. The positive-heavy ledger remains a transfer problem after schema repair. Normalization also changed some Dexter projections. MusicBrainz's projection was unchanged.
- **Typed evidence plus abstention reduced false merges.** WDC C produced 169 additional true pairs and 813 false pairs, for 17.21% added-pair precision. It retained only 0.87% of scored WDC pair evidence. For accepted relationships within original raw components, the trace contains 164 true and 20 false pairs. Across disconnected raw components it contains five true and 793 false pairs. These are observed trace strata. A scope-restricted run could make different selections.
- **The title-derived identifier rule has a specific parsing defect.** The check for unit-like tokens runs before punctuation is removed. A title feature can consequently treat 750-GB as a rare model identifier after normalization. Among accepted disconnected WDC false pairs, 356 shared only unit- or pack-like title keys. An example pairs HP 461135-B21 with 461135-S21 despite distinct part numbers. The audit shows an association with false pairs. It did not test a corrected parser or estimate its effect on final F1.
- **Dexter retrieval remains a distinct bottleneck.** A separate exact typed-identifier block audit kept the original block cap and made no downstream merges. Relative to the frozen candidate lists, the union gained 3.32–3.44 percentage points of missed-pair coverage on C0, 2.56–4.03 on C50 and 0.51–0.89 on C100. New anchor precision was 40.8–44.0%, 5.1–10.5% and 0.5–1.4%, respectively. Exact-key expansion alone cannot establish usable new matches across Dexter.
- **No-go for cloud execution.** C preserves MusicBrainz and improves Dexter C0, but it fails the product mean, product coverage and worst-graph criteria fixed before evaluation. Keep V1 as the benchmark-wide incumbent. A focused next test could fix unit- and pack-token parsing and prespecify separate WDC policies for discarded original edges and disconnected candidates. It would use existing labels and preserve the same recovery algorithm. The 1,800/200 budget reallocation and the 208-evaluation campaign were left unexecuted. The retained VM was independently verified as TERMINATED.

[WDC accepted-merge scope audit](GRAPHCR_V2_WDC_ACCEPTED_SCOPE.json) · [Dexter retrieval-only audit](GRAPHCR_V2_DEXTER_RETRIEVAL_OPPORTUNITY.json) · [Frozen protocol](../v2_verifier/FROZEN_DEVELOPMENT_PROTOCOL.json)
