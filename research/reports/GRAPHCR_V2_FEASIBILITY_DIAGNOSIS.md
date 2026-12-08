# GraphCR V2 feasibility diagnosis

**Decision.** Keep F1-Aware Iterative Fragment Recovery as the downstream algorithm. Do not launch the full campaign with the current verifier. Repair the attribute path and verify cross-component evidence locally first. The frozen seed‑31 MusicBrainz replay showed substantial gains and supports continuing this direction. V1 remains the validated full-benchmark incumbent.

## 1. Confirmed causes and accounting checks

**WDC has a concrete extraction bug.** The frozen allowlist looks up lowercase keys in a case-sensitive dictionary. The graph and original ALMSER CSVs supply Part Number, Capacity and Spindle Speed with capital letters. All 5,534 WDC records had a part number, 3,877 had capacity, and 3,420 had spindle speed. The six audited identity and text fields matched the original CSVs exactly. Nevertheless, the frozen V2 feature extractor supplied neither an identifier nor a numeric field for any WDC record. The ID agreement, ID conflict and numeric agreement coefficients are zero in the saved model. Fixing field names will restore inputs, but the fixed model's generalization remains unmeasured.

**WDC also has a large training-to-deployment shift.** The ledger was 97.4% positive. The retained, unqueried edges were 99.71% positive, and the 135 discarded cross-filter original edges were 92.59% positive. Positivity fell to about 0.04% in 60,963 retrieved pairs crossing truly disconnected raw components. The fitted intercept was 3.06, equivalent to approximately 95.5% evidence before feature contributions. Mean evidence over verified implied pairs was 96.45%, against 0.179% actual prevalence. Full-population AP was 0.0031 and AUROC 0.591. A prior/intercept correction alone preserves that ordering. A simple class rebalance or in-ledger calibration cannot establish a target-domain posterior.

**Implied-pair accounting and alignment reproduced.** Across all 13 graph and cache hashes, the audit checked ordered record IDs, exact ledger endpoints and labels, raw/filtered components, unordered pair uniqueness, non-match vetoes, the full Cartesian product of each scored fragment pair, and score sums. It regenerated all 26,000 ledger feature rows and up to 4,096 implied pair feature rows per graph. The saved coefficients reproduced every saved implied-pair prediction. Independent gold intersections reproduced the retrieved true-pair totals and all eligible TP and exposure totals. This found no evidence of row misalignment, duplicate exposure, wrong probability column or gate arithmetic errors.

**Other representation limitations.** The current feature code selects the first populated alias, so it can discard usable fields or select an unparsable identifier before another valid alias. It keeps one numeric string and takes the closest combination of any parsed numbers, with no unit or semantic check. It collapses identifier conflicts into a single feature and suppresses the conflict when another comparable identifier agrees. Char n-gram TF-IDF and generic text similarities provide limited protection against distinct nearby model variants, accessories, bundles and boilerplate. The audit establishes these code limitations and real false positives. Their individual causal effects on V2 F1 have not been measured.

## 2. What the feasibility gate actually measured

- Retrieved record-pair precision counts true matches among unique record-level retrieval anchors.
- Fragment proposal purity asks whether a verified fragment link contains any or only true implied pairs. This counts links, regardless of size.
- Complete implied-pair precision sums true relationships over all scored Cartesian products and divides by their total size.
- Eligible-pool precision applies the actual initial consistency, utility, veto and exposure conditions first. It pools relationships within each graph, then averages the 13 per-graph rates. This produced **22.30%**. Pooling all implied-pair observations across graphs instead gives **4.43%**.
- The utility and consistency curves rank eligible atomic proposals without looking at gold. They report precision over the cumulative implied-pair exposure and recovery over seed‑31 misses outside the filtered components. A separate greedy disjoint curve skips proposals whose fragment is already used. It deliberately omits iterative regrouping.
- Final clustering precision includes V1's existing predicted pairs and the pairs introduced by actual accepted merges. Only the three MusicBrainz graphs received a final replay in this diagnostic.

The pool contains mutually exclusive choices, though every atomic implied record pair occurs once. Removing overlap did little to rescue Dexter or WDC. Dexter's first 25 utility-ranked proposals had 0–15.0% pair precision across the nine graphs. Greedy disjoint selection over the full ranking gave 3.2–12.1%. WDC had 0% precision over its first 25 utility-ranked proposals and 0.56% over disjoint selection. WDC's first 25 ranked by mean consistency reached 17.6%, still below the approximately 49% new-pair precision needed for an F1-improving addition to its V1 partition. Large exposure can therefore promote harmful candidates when the score is inflated.

The 50% macro-pool gate is a conservative reliability screen. It is neither a proof of global V2 failure nor an estimate of selected precision. For a fixed incumbent, adding a nonempty set of pairs improves F1 exactly when its true pair precision exceeds half the incumbent F1. This criterion cannot be used with unrestricted gold during inference.

[Precision–coverage and precision–recovery plots](GRAPHCR_V2_RANKING_CURVES.png) · [All 13 curves and audit metrics](GRAPHCR_V2_FEASIBILITY_DIAGNOSIS.json)

## 3. Dataset-specific evidence and transfer

| Corpus | What the evidence shows |
|---|---|
| Dexter | Retrieval coverage is 22–39%, and verified implied-pair AP spans 0.014–0.121. AUROC of 0.76–0.87 indicates ranking signal, but false links dominate the working tail. In C0 at 0.30, exact agreement of independently projected primary model identifiers is 67.3% precise across 4,184 implied pairs, yet covers only 2,814 of 40,493 verified true pairs. There are 5,346 true pairs with literal model disagreement. Text false positives include Olympus E‑M1 versus Fujifilm X‑M1 kits with the same megapixel count, and DXG‑568 versus DXG‑565v cameras. Model variant, bundle and accessory cues are useful only with typed, corroborated evidence. C0 also hits the verification budget at every threshold. |
| MusicBrainz | Retrieval reaches 96–97% of cross-component misses and verified pair AP is 0.934–0.959. At 0.35, exact nonempty album agreement is 65.3% precise on 1,242 verified implied pairs. Exact artist and track number agreement are weaker on their own. The fitted model weights combined metadata cosine, track agreement and album overlap most strongly. Artist and duration also contribute. These associations document where the verifier finds discrimination, without isolating causal field contributions. |
| WDC | High retrieval recall coexists with a mostly negative retrieved pool. The raw-field probe finds six exact usable part-number matches among all 160,056 cached implied pairs, all true. This is very little coverage. There are 240 true implied matches with differing normalized part numbers. Literal spindle-speed disagreements had zero matches among 24,876 implied relationships, while 15 purchased matches had such disagreements. Capacity discrepancies also occur on true matches. Unchecked numeric strings and supplier part IDs cannot serve as universal vetoes. |

A five-nearest-ledger-distance diagnostic used fixed feature scaling and the ledger's 95th percentile self-excluded neighbor distance. The fraction of sampled newly retrieved disconnected pairs beyond that reference was roughly 21–31% for Dexter, 8–21% for MusicBrainz and 91% for WDC. The JSON records sampled distributions, feature means and missingness together with exact population counts for retained, discarded and disconnected pairs. This support statistic is descriptive and is not a calibrated confidence bound. With strong scope selection, neither importance weighting nor source-domain calibration can assure transfer without overlap and credible conditional invariance. [Covariate-shift assumptions](https://www.jmlr.org/papers/v8/sugiyama07a.html)

## 4. Bounded frozen replay

Only the original F1 arm, with its original evidence, candidate bank, thresholds, caps and tie-breaking, was evaluated on the three MusicBrainz graphs. The audit independently enumerated the final pair sets. The replay was separate from the campaign checkpoints and used no additional labels. Seed 31 is development evidence.

| MusicBrainz threshold | V1 F1 | Frozen V2 F1 | Gain | Added TP | Added FP | Largest recovered cluster |
|---|---:|---:|---:|---:|---:|---:|
| 0.35 | 87.27% | 94.93% | +7.65 pp | 2,488 | 365 | 8 |
| 0.40 | 85.72% | 96.40% | +10.68 pp | 3,352 | 400 | 8 |
| 0.45 | 82.18% | 97.04% | +14.87 pp | 4,431 | 445 | 8 |

The final gains coexist with 128, 136 and 153 individually harmful accepted operations, respectively. The largest groups stayed small in these runs. The replay establishes that frozen V2 can use good evidence to improve clustering. It does not isolate the F1 normalization or establish transfer to products.

[MusicBrainz 0.35 replay](v2_diagnostic_replays/musicbrainz_0.35_31.json) · [0.40 replay](v2_diagnostic_replays/musicbrainz_0.4_31.json) · [0.45 replay](v2_diagnostic_replays/musicbrainz_0.45_31.json)

## 5. One next method worth testing

**Use a typed, support-aware attribute verifier and keep the recovery optimizer fixed.** Canonicalize source field names against an explicit schema and reject alias collisions. Retain distinct slots for manufacturer model, OEM/spare part, barcode, capacity, speed and product role. Parse units before comparing numeric values. Extract candidate model tokens from titles when dedicated fields are missing, with provenance carried into pair features. Compare like identifier types and distinguish an observed incompatibility from missing or ambiguous evidence. Strip recurring retailer boilerplate and preserve specific version and variant tokens. Retain the MusicBrainz metadata representation.

Keep the regularized verifier and fit it only on the existing ledger. Validate source-side discrimination with endpoint-disjoint folds. Use an abstention rule for insufficient typed support or comparisons outside labeled feature support rather than defaulting to a high learned prior. Treat discarded original edges and truly disconnected retrieval as separate evidence strata. An edge or exact ID can prioritize verification, while acceptance still accounts for every implied relationship with unknown evidence handled conservatively. No universal one-record-per-source rule or literal part-number contradiction should enter the system.

**Zero additional labels are feasible for the repair and test.** There is evidence for a selective zero-label scope, particularly MusicBrainz, some Dexter identifiers and WDC weak edges. High-coverage disconnected WDC transfer remains unproven. WDC uses a fixed reconstructed input with upstream supervision and gold-conditioned eligibility. Retrieval extends the original paper's repair setting.

The baseline evidence run used 279 summed local worker seconds, approximately 531 MiB peak resident memory per worker and 184 MiB of caches. Typed field extraction is linear in input text and pair verification remains bounded by the existing caps. Use feature-support bins or a small indexed support check before doing expensive full-fragment verification. No GPU or original GraphCR retraining is needed for the zero-label experiment. Typed evidence extraction, retrieval and lightweight fitting would need new caches and measured runtime.

## 6. Minimum next evaluation

1. Fix and regression-test schema alignment locally without changing the frozen trial. Use fixture round-trips and checks that typed evidence survives to the ledger and candidate matrices. Test alias collisions, units, conflicting identifiers and missing values.
2. Freeze the repaired verifier and support rule using provenance, purchased labels and unlabeled feature distributions only. On seed 31, compare schema-only repair against the typed, support-aware verifier with the same retrieval bank first. Report slices for discarded edges and disconnected components, exposure, abstention, ranking and added-pair recovery. Attribute or identifier-based candidate expansion is a separate ablation if the initial comparison indicates a retrieval bottleneck. The already inspected gold diagnostics are developmental and should not be used to choose a cutoff.
3. If the repaired verifier produces useful evidence, run the unchanged recovery stage and signed-utility control on all 13 local cached configurations before considering the full campaign. Use the frozen other seeds for repeated-seed validation and a separate benchmark for stronger external evidence.
4. If supported disconnected candidates remain too sparse, consider a separately authorized 1,800 retained-edge plus 200 cross-component query arm. Sample across scope, model score and pair exposure, with logged inclusion probabilities, and reserve purchased labels for held-out checks. Compare to equally budgeted allocation controls and report net end-to-end changes. This requires retraining GraphCR and rebuilding V1 with the reduced upstream ledger, which can weaken the incumbent. It was not executed.

[Raw attribute audit](GRAPHCR_V2_RAW_ATTRIBUTE_AUDIT.json) · [Full diagnostic results](GRAPHCR_V2_FEASIBILITY_DIAGNOSIS.json)

