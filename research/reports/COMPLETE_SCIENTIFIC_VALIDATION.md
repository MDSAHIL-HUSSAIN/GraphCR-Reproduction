# Complete scientific validation of GraphCR-anchored partition refinement

## Verdict

**Verified for the saved seed-31 development runs.** The unweighted mean of 13 graph-level pairwise micro-F1 scores increased from **90.1883%** for the paired GraphCR incumbent to **91.1201%** for robust refinement, a gain of **0.9318 percentage points**. The single-model acceptance control reached **91.1184%**. Both refined arms improved F1 on every saved graph. The robust arm improved both precision and recall on every graph. No additional oracle answers were requested by either refinement arm.

**Preliminary as a research claim.** The experiment establishes a useful refinement effect on a common locally executed incumbent and development data. It does not establish generalization, inferential significance, exact equivalence to the authors’ run, or a useful marginal effect from robust acceptance. The local WDC graph was reconstructed with upstream label supervision and has a different reference population from the one indicated in the paper. The entire WDC gap over the published bar cannot be attributed to refinement.

[Independent CSV](COMPLETE_SCIENTIFIC_VALIDATION.csv) · [Detailed JSON](COMPLETE_SCIENTIFIC_VALIDATION.json) · [Audit script](audit_partition_refinement.py) · [Figure 7 digitization](GRAPHCR_FIGURE7_DIGITIZATION.json)

## 1. Correctness, provenance and coverage

**Verified.** The campaign manifest, completion record, 13 raw records, 13 membership/ledger bundles, and execution logs agree. The original coordinator and the parallel workers together completed all rows. The eight staged result pairs are byte-identical to their published copies in the canonical local run directory. The audit recomputed job, code and per-file graph hashes and matched all 13 input checksums against both the saved run and E01. The source audit pins the actual patched vendor tree and the experimental adapter. It does not infer byte identity with the official GitHub code.

An independent reader parsed raw CSV metadata and vertex files for Dexter and JSON vertices for MusicBrainz and WDC. Explicit unordered pair enumeration and set intersections produced TP, FP and FN. Precision and recall were computed from those counts and F1 by their harmonic mean. A second computation used within-cluster gold-ID multiplicities as a check. All 39 arm rows matched the saved values within an absolute tolerance of `1e-14`. Each gold record appeared exactly once in every arm and no foreign records appeared. Gold-ID maps were identical across thresholds within each dataset. All nine Dexter graphs were byte-identical to their archived members and their explicit `gold_standard.csv` pair sets exactly matched metadata-derived gold. All three MusicBrainz input graphs were byte-identical to the official repository’s vendored test-data files. Ground truth therefore matches the available benchmark sources for those graphs. WDC gold IDs were independently checked against the raw ALMSER source fields.

The exact local counts per dataset are 21,023 records and 368,546 true pairs for Dexter C0, 9,608 and 38,084 for C50, 8,123 and 16,014 for C100, 19,375 and 16,250 for MusicBrainz, and 5,534 and 7,803 for the reconstructed WDC. The Dexter variants retain their supplied archive populations. The WDC records are exactly those incident to positive candidate pairs in the preparation pipeline and are a subset of 10,795 raw source records. The use of a WDC subset follows the paper’s general protocol, but the local population cannot be certified as the authors’ exact subset. All available local records were evaluated.

The audit independently rebuilt connected components before and after source-aware filtering, using the rule that an edge survives when it attains a tied maximum towards the other record’s source at either endpoint. Every saved cluster lies in one such component, all independently reconstructed region counts matched the logs, and the largest 1,160-record MusicBrainz region was processed and edited. Singleton output records add zero predicted pairs. Screening limits which partitions are reconsidered. It never removes records from evaluation. A future reproduction should save the complete feature matrices, graph order, region input and classifier outputs so they can be audited directly.

[Manifest](../refinement_runs/manifest.json) · [Completion record](../refinement_runs/last_invocation.json) · [Parallel log](../refinement_runs/parallel_assist.out.log) · [Original code](https://github.com/vicolinho/graphCR)

## 2. Fairness of the local comparator

**Verified for the within-run intervention.** Each graph is read once, filtered with the original GraphCR rule, and featurized once using f01. This is the paper’s features 0 through 9, including similarity and link-category information. The loader seeds Python and NumPy at 31 and uses zero injected noise. The adapter de-duplicates edge vectors using the first representative, then uses the vendored farthest-first initialization, dataset-specific bootstrap or bootstrap extension, and Random Forest CV search. The single fit provides the hard predictions for the vendored support-based repair and the soft scores for both refinement arms. The baseline has no soft-score decision step. The two refinement arms receive identical scores, labels, record ordering and baseline membership and reinitialize identical seed-31 candidate generation and truth draws. They differ in the acceptance statistic. The baseline is constructed before those calls. All three arms are evaluated against the same gold and metric. No evidence was found that exporting pair IDs or calling `predict_proba` after repair changes the fitted model or incumbent partition. Saved files do not include the fitted estimators, sample row trace or probabilities, so exact byte-level replay of those intermediates cannot be certified.

**Preliminary for upstream execution equivalence.** The adapter reproduces the official algorithm’s major stages and calls its actual last-stage repair function. It is a budget-accounted implementation. The original experiment driver builds labels for the entire candidate array for simulated oracle access and diagnostics. Its bootstrap selectors rank without reading those target labels, then return labels at chosen indices. The adapter instead passes placeholders and performs oracle lookups only after selection. The vendored port adds blockwise cosine evaluation, streaming integer vote aggregation, index returns, and an explicit job count. Blockwise floating-point operations and edge traversal can change near ties. The runtime used NetworkX 2.8.7 where the paper reports 2.8.2. GraphCR support repair can depend on visitation order in ties. The adapter also supplies singleton membership for nodes absent from the support routine output. That behavior cannot add or remove any match pair returned by the support routine. No run used the seed or RF fallback. An unmodified-driver agreement run with identical files, ordering, libraries and a matching oracle accounting specification would be needed to prove exact execution equivalence.

The measurable baseline difference is WDC warm-start accounting. The adapter charged unique answers from discarded attempts and trained on 1,988 rows. The official driver resets its nominal budget to the retained initial batch, so it can train on 2,000 rows while treating discarded seed probes differently. An existing separately executed local WDC GraphCR shard, on the same hashed graph with seed 31, f01, bootstrap and nominal budget 2,000, scored **97.8960%** versus the paired **97.8762%**. The robust result of **98.0400%** also exceeds that existing shard by **0.1440 pp**. This cross-check bounds the observed difference for that shard and does not establish exact equivalence for every graph.

[Adapter](../graphcr_incumbent.py) · [Runner](../run_partition_refinement.py) · [Vendor experiment driver](../../vendor/graphCR/graphCR/evaluation/al_famer.py) · [WDC baseline shard](../../results/local/shards/cfg-e481ee665a77d041.json)

## 3. Oracle accounting and data leakage

**Verified at the repair stage.** Each ledger contains exactly 2,000 distinct unordered pairs, no self-pairs and no duplicate saved rows, for 26,000 graph-query observations across runs. Every ledger pair was an observed edge in the independently reconstructed filtered graph, and every answer agreed with independently enumerated benchmark truth. The audit counted logical calls from the warm-start shapes and final training rows because the saved ledger records cache misses only.

- On the first 12 graphs, one 20-pair warm-start batch and 1,980 active-learning calls used 2,000 unique oracle answers each. On WDC, 20 seed attempts at 20 calls each and 1,968 active calls imply **2,368 calls**, of which **368** were cache hits. Twenty retained seed rows and 1,968 active rows gave 1,988 training rows. Twelve distinct purchased pairs did not enter the final fit. Their graph-repair constraints were available to the two refined arms as part of the shared ledger. The exact identity and order of cache hits by phase cannot be recovered from the ledger and shape logs.
- RF search cross-validates the already labeled training rows. No extra labels were allocated to RF selection or refinement calibration. RF probabilities are used as heuristic evidence, with no calibrated refinement posterior implied. The three evidence centers, weights, penalties and acceptance margin are fixed for the evaluated version. Their selection is part of benchmark development and should be recorded as such.
- There is no path from benchmark gold to candidate generation, suspicion screening, probability weighting, simulated truth draws, agreement scoring or repair acceptance except through bought labels, the fitted model and the fixed input graph. The refinement receives region IDs, incumbent memberships, observed RF scores and already answered pairs. It has no oracle handle or gold map. The gold map is used by the runner's query callback and by final metrics after decisions are returned. The vendored filtering and feature functions inspect graph structure, similarity and source, with no gold field used for features. Candidate states enforce bought labels, but the original GraphCR state is still eligible as an output decision. This explains residual violations of known labels, detailed below.
- The paper’s standard F1 includes queried pairs. Recomputing after excluding the 2,000 downstream queried pairs on each graph still yielded positive robust gains on all 13 graphs, with an average of **+0.7403 pp**, from **89.8387%** to **90.5790%**. This diagnostic leaves indirect propagation through transitivity, and WDC upstream graph supervision, intact. It is not an untouched-test estimate.

**Invalid as an end-to-end 2,000-label WDC claim.** The WDC graph was generated before this run with 1,000 upstream ALMSER labels, including label-stratified seed selection and 3-fold calibration on the selected labels. There were 536 upstream training pairs among the graph edges and 199 upstream selections overlapped the downstream GraphCR ledger. Thus **2,801 distinct supervised training pairs** were used end to end for WDC, in addition to use of the complete raw pair labels to define the eligible record subset. Section 5.1.2 of the paper also describes 1,000 upstream labels and calibration, but its exact preparation and training trace are unavailable here. The common WDC graph and its supervision are held fixed across all three arms. The WDC result is valid as a paired fixed-input repair comparison. An end-to-end held-out WDC claim would require split-first preparation or an author graph with a verifiable protocol.

[Oracle and model adapter](../graphcr_incumbent.py) · [Refinement code](../partition_refinement.py) · [WDC preparation](../../scripts/prepare_wdc.py) · [WDC upstream query trace](../../checkpoints/wdc_active_learning_trace.json)

## 4. Published versus paired versus refined

**Verified as a comparison of plotted values.** Figure 7, §5.5 and Table 3 identify the dark-green series as GraphCR-2000 using the perfect oracle, the baseline comparison feature combination and dataset-specific active learning. Section 5.1.2 calls the metric micro-F1 and says each experiment was repeated three times. It does not provide the per-seed Figure 7 results or an exact aggregation trace. The figure does not print exact numerical bar labels. Table 4 is a different setup and Table 5 supplies exact runtimes, neither supplying exact Figure 7 F1 values. The local paper’s physical page 18 was inspected at high resolution. The independent digitizer selected the dark-green vector rectangles and used the actual top and bottom F1 axis lines. The transform was `1 - 0.5*(y_bar - y_1)/(y_0.5 - y_1)`. The top-panel anchors are 85.022 and 175.922 PDF points, and the lower-panel anchors are 206.594 and 297.494. The axes span 0.5–1.0. The uncertainty allowance is **±0.10 pp** for extracting the plotted height from vector geometry. It is a conservative display allowance, not an error bar, confidence interval or claim about unpublished runs. The prior ±1.0 pp raster allowance is included as a sensitivity check.

| Dataset | Threshold | Figure 7 GraphCR F1 | Paired GraphCR F1 | Single F1 | Robust F1 | Gain over figure (pp) | Gain over paired (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dexter C0 | 0.30 | 89.610% | 90.268% | 91.174% | 91.164% | +1.554 | +0.896 |
| Dexter C0 | 0.50 | 90.632% | 90.212% | 91.045% | 91.059% | +0.427 | +0.847 |
| Dexter C0 | 0.70 | 90.082% | 90.528% | 90.829% | 90.866% | +0.784 | +0.338 |
| Dexter C50 | 0.30 | 91.726% | 91.110% | 92.721% | 92.657% | +0.932 | +1.547 |
| Dexter C50 | 0.50 | 90.793% | 91.778% | 93.232% | 93.265% | +2.472 | +1.487 |
| Dexter C50 | 0.70 | 92.031% | 91.595% | 92.328% | 92.331% | +0.300 | +0.736 |
| Dexter C100 | 0.30 | 91.561% | 92.559% | 93.644% | 93.669% | +2.108 | +1.110 |
| Dexter C100 | 0.50 | 92.878% | 93.345% | 94.065% | 94.062% | +1.184 | +0.717 |
| Dexter C100 | 0.70 | 91.898% | 91.611% | 92.281% | 92.281% | +0.383 | +0.670 |
| MusicBrainz | 0.35 | 86.440% | 85.945% | 87.314% | 87.275% | +0.835 | +1.330 |
| MusicBrainz | 0.40 | 85.043% | 84.900% | 85.688% | 85.717% | +0.674 | +0.817 |
| MusicBrainz | 0.45 | 80.981% | 80.722% | 82.180% | 82.176% | +1.195 | +1.454 |
| WDC | -1.00 | 91.287% | 97.876% | 98.040% | 98.040% | +6.753 | +0.164 |

The newly digitized Figure 7 mean is **89.6124%**. The earlier rounded raster mean was **89.3846%**. The robust arm is numerically above all 13 vector-read bars by more than ±0.10 pp. With the coarser ±1.0 pp allowance applied to the revised centers, **6 of 13** exceed the allowance. The robust mean margin over the vector-read paper scores is **+1.5077 pp** across 13 and **+1.0706 pp** excluding WDC. These are cross-run descriptive differences. The paired mean gain excluding WDC is **+0.9958 pp**.

**WDC discrepancy.** The paper bar is **91.2871%**. The local paired baseline is already **97.8762%**, a **+6.5891 pp** difference, versus **+0.1638 pp** added by refinement. The vector check rules out digitization as the primary explanation. The paper’s Table 2 reports approximately 5.3K records and 6.8K matches, versus 5,534 and 7,803 locally. The paper’s Table 5 reports 532 initial WDC clusters. The local raw graph has 1,801 components, including 24 isolated records. The local WDC input alone scored about 97.34% in the earlier evaluation. The reconstructed graph and gold population are therefore a documented mismatch relevant to interpreting the result. The individual effects of graph construction, candidate universe, model/training choices and seed variability cannot be quantified without the authors’ artifacts or a controlled reconstruction. Do not attribute the full WDC gap to the method.

[Published GraphCR paper and attribution](https://pubs.dbs.uni-leipzig.de/research/publications/graph-metrics-driven-record-cluster-repair-meets-llm-based-active-learning) · [Figure 7 vector measurements](GRAPHCR_FIGURE7_DIGITIZATION.json) · [Original raster procedure](../results/REFERENCE_EXTRACTION.md)

## 5. Precision, recall and F1 effects

**Verified.** Both precision and recall improved on all 13 configurations under robust refinement. The single-model arm also improved the mean of both metrics. In robust versus baseline totals there were 13,579 newly predicted true pairs, 2,013 true pairs removed, 1,484 false pairs introduced and 8,520 false pairs removed. Net changes were **+11,566 TP, −7,036 FP and −11,566 FN**. Individual accepted edits can still hurt. The comparisons by graph, all three arms' exact counts, and the residual-error diagnostics are in the CSV and JSON.

| Dataset | Threshold | GraphCR precision | Robust precision | GraphCR recall | Robust recall | GraphCR F1 | Robust F1 | ΔTP | ΔFP | ΔFN | ΔF1 (pp) | Relative F1 gain | Remaining F1 deficit reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dexter C0 | 0.30 | 96.66% | 97.23% | 84.67% | 85.81% | 90.27% | 91.16% | +4,202 | -1,781 | -4,202 | +0.896 | 0.99% | 9.21% |
| Dexter C0 | 0.50 | 95.61% | 96.39% | 85.39% | 86.28% | 90.21% | 91.06% | +3,304 | -2,540 | -3,304 | +0.847 | 0.94% | 8.66% |
| Dexter C0 | 0.70 | 97.63% | 97.87% | 84.39% | 84.79% | 90.53% | 90.87% | +1,486 | -774 | -1,486 | +0.338 | 0.37% | 3.57% |
| Dexter C50 | 0.30 | 97.11% | 97.79% | 85.81% | 88.04% | 91.11% | 92.66% | +850 | -213 | -850 | +1.547 | 1.70% | 17.40% |
| Dexter C50 | 0.50 | 96.99% | 97.82% | 87.09% | 89.12% | 91.78% | 93.26% | +770 | -271 | -770 | +1.487 | 1.62% | 18.08% |
| Dexter C50 | 0.70 | 97.34% | 98.83% | 86.49% | 86.63% | 91.60% | 92.33% | +54 | -510 | -54 | +0.736 | 0.80% | 8.75% |
| Dexter C100 | 0.30 | 97.04% | 97.77% | 88.47% | 89.90% | 92.56% | 93.67% | +228 | -104 | -228 | +1.110 | 1.20% | 14.92% |
| Dexter C100 | 0.50 | 97.67% | 98.38% | 89.38% | 90.11% | 93.35% | 94.06% | +116 | -103 | -116 | +0.717 | 0.77% | 10.77% |
| Dexter C100 | 0.70 | 97.93% | 98.91% | 86.06% | 86.49% | 91.61% | 92.28% | +69 | -138 | -69 | +0.670 | 0.73% | 7.99% |
| MusicBrainz | 0.35 | 95.68% | 96.65% | 78.01% | 79.56% | 85.94% | 87.27% | +252 | -124 | -252 | +1.330 | 1.55% | 9.46% |
| MusicBrainz | 0.40 | 97.03% | 97.91% | 75.46% | 76.23% | 84.90% | 85.72% | +124 | -110 | -124 | +0.817 | 0.96% | 5.41% |
| MusicBrainz | 0.45 | 96.00% | 99.01% | 69.64% | 70.23% | 80.72% | 82.18% | +97 | -357 | -97 | +1.454 | 1.80% | 7.54% |
| WDC | -1.00 | 99.85% | 100.00% | 95.98% | 96.16% | 97.88% | 98.04% | +14 | -11 | -14 | +0.164 | 0.17% | 7.71% |

Relative gain divides the absolute F1 gain by the paired GraphCR F1. Deficit reduction divides it by one minus that F1. These figures are descriptive, particularly for WDC where a high baseline makes the denominator small.

## 6. What generated the gain

**Verified.** The gain belongs to the added refinement pipeline as a whole. The single-model arm still uses the same three-model bank builder, all constraints and all truth-sample construction. It uses only the central model for the acceptance statistic. This is an ablation of the robust decision rule, not of multi-scenario candidate generation. The graph-level mean robust gain over single is **+0.00166 pp**. Using full precision, robust wins **6**, ties **2**, and loses **5**. Its worst difference is **−0.06409 pp** on Dexter C50 0.30, and its largest positive difference is **+0.03673 pp** on Dexter C0 0.70. Robust has **394 more TP** and **179 more FP** than single when pooled. Relative to single it improves pooled recall and lowers pooled precision. The effect is too small in this study to justify robust acceptance on F1 grounds alone. This is no proof of practical equivalence outside these runs.

| Comparison | Wins | Ties | Losses | Mean gain (pp) |
| --- | --- | --- | --- | --- |
| Single vs GraphCR | 13 | 0 | 0 | +0.93012 |
| Robust vs GraphCR | 13 | 0 | 0 | +0.93178 |
| Robust vs single | 6 | 2 | 5 | +0.00166 |

| Arm | Screened regions | Accepted | No accepted edit | Splits | Merges | Reassignments | True F1 gain | True F1 tie | True F1 loss | Candidate scores (minimum) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single | 4838 | 1067 | 3771 | 410 | 359 | 298 | 935 | 11 | 121 | ≥16,118 |
| Robust | 4838 | 1001 | 3837 | 377 | 334 | 290 | 903 | 9 | 89 | ≥15,454 |

Each accepted region was edited once in both variants, so its before and after states can be reconstructed and scored in logged decision order against true gold. The report also records standalone effects with the other regions fixed. “Split” and “merge” refer to membership refinement or coarsening. A reassignment both splits at least one old cluster and merges pieces into at least one new cluster, even if the total cluster count stays unchanged. Candidate counts are lower bounds because full banks, exact incumbent membership in each bank, and rejected move scores were not saved. A region with no acceptance may have contained several rejected candidates.

Among 66 regions changed only by single acceptance, robust retained the baseline in **28** where keeping it had higher true F1, **36** where it forfeited a real gain, and **2** ties. For example, robust abstention on Dexter C50 0.30 region `5f43bb323fd5b66f697673d7` avoided 14 false pairs. On Dexter C0 0.70 region `5f3ba61e3fd5b671b2200315` it forfeited a single-model edit that added 164 true pairs and 12 false pairs, a net standalone F1 gain. Both arms edited another 48 differing regions. Relative to the single final state, robust had 18 favorable standalone replacements, 26 unfavorable and 4 ties there. This is a retrospective comparison of memberships. The exact reason each omitted candidate failed the robust check cannot be recovered from the accepted-only log. Robust also leaves **10 directly queried contradictions** (all included nonmatches) across four Dexter graphs, versus **0** for single and **1,475** for the incumbent. The baseline state can be retained despite a purchased constraint. The robust rule is conservative with respect to its own model scores, with no guarantee of consistency with all labels or improved realized F1.

**Unsupported at component level.** Neither the contribution of the multiway bank nor that of the paired F1 criterion is isolated. The minimum informative follow-up is a replay on frozen regions with the same ledger, model scores, seed, truth samples and candidates. Compare the existing central expected-F1 rule with the same candidates ranked by central evidence (MAP-style) under a fixed threshold specified in advance. For the generator, use the same expected-F1 rule with a restricted bank consisting of the incumbent and simple split/merge candidates, then compare to the full bank. A 2×2 adds the interaction. Include a deterministic label-only repair to test whether enforcing already purchased labels explains most of the gain. Candidate logs must include rejected alternatives and gains under each criterion. A genuinely central-only proposal bank is a separate lower-complexity control. Cached regions were not saved for these runs, so this replay needs one future instrumented artifact-capture pass or retraining when cached predictions are unavailable. No ablation was launched.

[Decision rules and candidate bank](../partition_refinement.py) · [Region-level outcomes](COMPLETE_SCIENTIFIC_VALIDATION.json)

## 7. Failure modes, examples and recall ceilings

**Verified on the saved graphs.**

- **Beneficial multiway split.** Dexter C0 0.30 region `5f3ba61e3fd5b671b22001e8` split a 20-record cluster into 16, 3 and 1 records. This removed 67 false pairs and no true pairs.
- **Beneficial merge.** Dexter C50 0.30 region `5f43bb323fd5b66f69767550` combined groups of 11, 7 and 1 into a pure 19-record cluster, recovering 95 true pairs without adding false pairs.
- **Beneficial reassignment.** In the 55-record Dexter C50 0.30 region `5f43bb323fd5b66f69767369`, the robust arm added 59 true pairs, lost six true pairs, removed 47 false pairs and added none. A different 16-record region `5f43bb323fd5b66f69767503` lost a net 11 true pairs and removed no false pairs. This is a harmful accepted reassignment despite improved graph-level F1.
- **MusicBrainz 0.35.** The older Impact GraphCR run ended with a 1,118-record output cluster contributing 623,449 FP. Under the revised adapter, the input still has a 1,160-record filtered component, but GraphCR alone brings the largest output cluster on this graph down to 14. The revised architecture avoids the catastrophic initialization and the unobserved-pair query budget of v0.1.0. Most of this recovery is due to retaining the GraphCR incumbent. The largest input component is edited from 613 to 599 clusters, netting **+58 TP and −32 FP** within that component. Over the full graph, robust changes 12,676 TP, 572 FP and 3,574 FN to **12,928 TP, 448 FP and 3,322 FN**. It leaves a 14-record cluster containing 14 distinct true entities, responsible for 91 FP, and 1,420 fragmented entities versus 1,509 before refinement. The single-model arm scores 87.3136% here, ahead of robust at 87.2747%.
- **WDC.** Three robust region reassignments produce 7,503 TP, no FP and 300 FN. The 300 missed true pairs fall outside the filtered region boundary, so extra search within eligible regions cannot improve this fixed-graph result. The published comparison still inherits the reconstruction caveat.

A component-only oracle ceiling counts every ground-truth pair whose two records fall in the same region. It is attainable by intersecting true entities with regions if arbitrary within-region subsets are allowed. The additional observed-connectivity rule can lower the pure-partition ceiling. The connectivity-constrained column requires within-entity observed paths, and is a recall bound **when zero FP is required**. It is not a general recall upper bound for impure predictions, and it does not replace the broader component ceiling. The counts under “missed inside” measure room within the region boundary, without guaranteeing that the bank can propose every such recovery.

| Dataset | Threshold | Raw recall ceiling | Filtered recall ceiling | Connected, zero-FP recall ceiling | Robust recall | FN outside filtered | FN inside filtered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dexter C0 | 0.30 | 89.00% | 87.87% | 87.70% | 85.81% | 44,705 | 7,599 |
| Dexter C0 | 0.50 | 88.88% | 87.46% | 87.39% | 86.28% | 46,208 | 4,345 |
| Dexter C0 | 0.70 | 87.30% | 85.45% | 85.35% | 84.79% | 53,627 | 2,414 |
| Dexter C50 | 0.30 | 91.04% | 91.03% | 90.85% | 88.04% | 3,417 | 1,139 |
| Dexter C50 | 0.50 | 90.37% | 90.36% | 90.25% | 89.12% | 3,670 | 475 |
| Dexter C50 | 0.70 | 86.85% | 86.84% | 86.78% | 86.63% | 5,010 | 80 |
| Dexter C100 | 0.30 | 92.02% | 92.02% | 91.73% | 89.90% | 1,278 | 340 |
| Dexter C100 | 0.50 | 91.35% | 91.35% | 91.19% | 90.11% | 1,386 | 198 |
| Dexter C100 | 0.70 | 86.67% | 86.67% | 86.54% | 86.49% | 2,135 | 29 |
| MusicBrainz | 0.35 | 82.19% | 81.99% | 81.74% | 79.56% | 2,926 | 396 |
| MusicBrainz | 0.40 | 77.02% | 77.01% | 76.85% | 76.23% | 3,736 | 127 |
| MusicBrainz | 0.45 | 70.45% | 70.45% | 70.35% | 70.23% | 4,802 | 35 |
| WDC | -1.00 | 99.47% | 96.16% | 96.16% | 96.16% | 300 | 0 |

Across the 13 rows, **173,200 of 190,377** remaining missed-pair observations (**90.98%**) are outside the allowed filtered regions. This includes repeated truth pairs across thresholds. These misses dominate the headroom for the current graph family. The strongest next methodological opportunity is a budget-controlled way to propose a small number of reversible cross-region joins using existing evidence, with the same 2,000-label cap, a held-out benchmark and separate accounting for added false matches. Within current regions, the complete candidate bank would help diagnose harmful edits and the unchanged 14-record MusicBrainz cluster. These are hypotheses prompted by post-hoc analysis. Gold identities and these diagnostics were not used to select evaluated edits.

[Old failure analysis](FAILURE_CASE_ANALYSIS.md) · [Full region and entity diagnostics](COMPLETE_SCIENTIFIC_VALIDATION.json)

## 8. Runtime and resource cost

**Verified from saved timers on the local Windows host.** Summed elapsed time inside 13 workers was **4,027.7 s** (67.13 min), while campaign elapsed was approximately **3,267.9 s** (54.46 min), measured from manifest to completion checkpoints. The two differ because eight results were produced in the auxiliary parallel stage, and the campaign includes orchestration overhead. Worker elapsed time is not aggregate CPU time.

| Dataset | Threshold | Common path (s) | Single only (s) | Robust only (s) | Worker total (s) | Robust/common path | Paper Table 5 feature/repair/total (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dexter C0 | 0.30 | 1,273.41 | 13.56 | 13.11 | 1,300.20 | 1.03% | 79.13/2.16/572.23 |
| Dexter C0 | 0.50 | 1,107.20 | 13.00 | 12.70 | 1,133.00 | 1.15% | 79.86/2/558.23 |
| Dexter C0 | 0.70 | 400.28 | 12.63 | 12.86 | 425.90 | 3.21% | 67.57/1.62/479.36 |
| Dexter C50 | 0.30 | 190.33 | 2.11 | 2.12 | 194.64 | 1.11% | 4.23/0.44/138.95 |
| Dexter C50 | 0.50 | 157.88 | 1.95 | 1.94 | 161.84 | 1.23% | 3.88/0.56/127.5 |
| Dexter C50 | 0.70 | 129.40 | 1.51 | 1.53 | 132.52 | 1.18% | 3.16/0.7/96.18 |
| Dexter C100 | 0.30 | 104.41 | 1.26 | 1.26 | 107.00 | 1.20% | 3.37/0.7/151.16 |
| Dexter C100 | 0.50 | 100.79 | 1.16 | 1.17 | 103.19 | 1.16% | 3.3/0.67/148.3 |
| Dexter C100 | 0.70 | 92.59 | 0.83 | 0.81 | 94.30 | 0.88% | 2.21/0.8/111.25 |
| MusicBrainz | 0.35 | 113.00 | 1.90 | 1.90 | 116.97 | 1.68% | 11.1/1.56/74.34 |
| MusicBrainz | 0.40 | 95.08 | 1.43 | 1.41 | 98.12 | 1.49% | 5.81/2.13/88.95 |
| MusicBrainz | 0.45 | 91.30 | 1.05 | 1.07 | 93.62 | 1.17% | 2.89/1.19/48.3 |
| WDC | -1.00 | 65.61 | 0.38 | 0.39 | 66.42 | 0.59% | 0.085/0.2/17.96 |

The upstream timer includes file identity verification and loading, filtering and features, active learning, RF model selection and fit, original support-based repair, and conversion to refinement inputs including extracting `predict_proba` scores. It is therefore a common-path timer and slightly broader than a clean original-only baseline timer. Separate stage timers did not exist. Log modification times cannot reliably split these phases, and comparing them with original Table 5 times would mix hardware, concurrency and timer definitions.

The robust refinement alone used **52.27 s**, or **1.33%** of the common-path elapsed time across jobs, and ranged **0.39–13.11 s** per configuration. The single-model arm used **52.77 s**, and both variants together added **105.04 s** (2.68% of the common path) before residual scoring and output. Since each arm independently rebuilds its bank in this implementation, the robust/single timing comparison mostly reflects shared work. These are observed internal timings in the campaign, with variable background load and parallel scheduling. A controlled baseline-versus-refinement end-to-end measurement should use the same worker count and record stage-level timers and peak RSS for the whole process tree.

**Unsupported for exact peak RAM; GPU not applicable to this implementation.** The refinement experiment has no per-worker or campaign peak memory monitor. Prior runtime checks sampled working set, not peak. A snapshot during three-way execution showed an active Dexter worker near 1.55 GiB and about 2.4 GiB physical memory available on the host. Exact experiment peaks remain unmeasured. The fitted code uses CPU Random Forests, CPU graph processing and NumPy, with no GPU kernels or recorded VRAM counter. The full campaign completing establishes practical execution on this laptop. It does not establish controlled speedup or an absolute peak-memory requirement.

[Saved timers](COMPLETE_SCIENTIFIC_VALIDATION.csv) · [Parallel execution log](../refinement_runs/parallel_assist.out.log)

## 9. Statistical reliability and frozen confirmation

**Verified descriptive results.** The seed-31 mean absolute gain is **+0.9318 pp**, median **+0.8474 pp**, range **+0.1638 to +1.5471 pp** and sample SD **0.4346 pp** over 13 paired configurations. Since every delta is positive, mean signed and mean absolute gains coincide here.

| Variant | GraphCR mean | Single mean | Robust mean | Robust gain (pp) | GraphCR pooled | Robust pooled |
| --- | --- | --- | --- | --- | --- | --- |
| Dexter C0 | 90.336% | 91.016% | 91.030% | +0.694 | 90.335% | 91.030% |
| Dexter C100 | 92.505% | 93.330% | 93.337% | +0.832 | 92.511% | 93.345% |
| Dexter C50 | 91.494% | 92.760% | 92.751% | +1.256 | 91.495% | 92.754% |
| MusicBrainz | 83.856% | 85.060% | 85.056% | +1.200 | 83.901% | 85.112% |
| WDC | 97.876% | 98.040% | 98.040% | +0.164 | 97.876% | 98.040% |

Across all rows the unweighted graph means for GraphCR, single and robust are **90.1883%, 91.1184% and 91.1201%**. Directly pooling all TP, FP and FN across graph runs gives **90.3383%, 91.0924% and 91.1031%**. The latter weights graphs by their pair counts and repeats records and pairs that occur across thresholds. It is a combined graph-run summary and should never be interpreted as a single deduplicated test population.

**Preliminary for repeatability and generalization.** The three thresholds within each variant share records and labels, the Dexter variants share a common source corpus, and there are only three broad domains. Treating all 13 signs as independent would be pseudoreplication. A two-sided exact sign-flip test on three independent domains cannot reach 0.05 even with all positive differences. Its smallest attainable p-value is 0.25. At least six independent blocks are needed merely for the *possibility* of a two-sided sign test below 0.05, even if all signs are positive. That is not a power calculation. A paired bootstrap over non-overlapping dependence blocks could quantify within-corpus uncertainty if the blocks respect both shared gold entities and proposed clusters. Bootstrapping individual pairs would underestimate uncertainty. It cannot create new independent datasets, and with three domains a domain bootstrap or Bayesian hierarchical interval would be highly unstable or prior-sensitive. For this development result report descriptive effect sizes, domain summaries and individual graphs. For confirmation, pair methods by graph and seed and average thresholds within corpus before making a domain-level comparison. Report per-seed effects and the seed-by-corpus interaction. More independent benchmarks and an effect-size/power target are needed for a defensible generalization interval. [Demšar’s multiple-dataset comparison](https://jmlr.org/papers/v7/demsar06a.html) · [Corani et al., hierarchical comparisons](https://doi.org/10.1007/s10994-017-5641-9)

**Freeze.** The successful version, inputs, budget, feature definitions, seed-31 config, model use, support repair, data checksums, code hashes and software are captured in the existing manifest and detailed audit JSON. No architecture, hyperparameter or original baseline was changed in this audit. A proposed *prospective* first check, subject to approval, uses seeds **41, 59 and 71** across all 13 configurations with no tuning. Seed 31 stays in the development record and is not counted as one of the three. Three new seeds estimate sensitivity to algorithm randomness on the same benchmark and provide no clean test of out-of-benchmark generalization. A 39-run confirmation is a practical first check with no claim that three is universally sufficient. Freeze comparison metrics, WDC eligibility, primary paired endpoint and any equivalence margin before opening those results. A held-out corpus selected before tuning is still required for independent generalization evidence.

## 10. Research novelty

For a region, each allowed partition `C` receives an evidence score equal to the sum of its within-cluster signed edge weights minus `lambda * sum(log(n_k!))` over cluster sizes. Each edge weight is the centered, clipped log odds of its observed RF score, scaled down by endpoint degree. Queried edges enter as must-link or cannot-link constraints. The algorithm enumerates feasible partitions for at most five must-link blocks. Larger regions use signed local moves, three restarts per evidence model and two starts. The union receives scenario-specific softmax weights. Each scenario draws 96 candidate truth partitions per region and combines the regional pair counts to evaluate graph-wide micro-F1. The difference for a move is evaluated on common truths under one scenario for the control or under all three with the minimum expected improvement for robust acceptance. The incumbent is an available decision, including in later sweeps. Candidate draws are constrained and cannot express missed matches across regions. Robustness here is sensitivity to three selected scoring variants. Order, bank support and fixed scoring settings still influence the decision.

**Preliminary.** The defensible contribution is an application-specific, testable decision procedure for refining a GraphCR partition: restrict proposals and truth candidates to feasible multiway partitions on observed regions and previously queried constraints, then compare candidate and incumbent under common uncertain partitions using the graph-wide F1 denominator. The exact paired improvement is the difference of two F1 scores on a common truth sample. By linearity its expected value equals the difference of expected F1. Pairing can reduce Monte Carlo variance, and the operating contribution is the use of this criterion together with an anchored, reversible, constrained search. It is not a novel F-measure or a guarantee that simulated truth is well calibrated. The finite candidate bank is used for both possible worlds and possible decisions, so an important risk is a self-confirming candidate set.

| Closest work | What is established there and what remains distinct here |
|---|---|
| Original GraphCR (2025) | Original graph features, supervised edge classification and support-based conflict repair already exist. The change is a second-stage decision over full component partitions with a retained incumbent, plus expected graph-wide paired F1 and reuse of the same oracle ledger. [GraphCR](https://doi.org/10.1145/3735511) |
| Correlation clustering and lifted multicuts | Signed edge agreement, transitive graph partitions, connectedness and local multicut search are established. The refinement uses a signed agreement-like energy and restricts search with labels. Graph-wide decision utility is an extra layer. [Bansal et al.](https://doi.org/10.1023/B:MACH.0000033116.57574.95) · [Horňáková et al.](https://proceedings.mlr.press/v70/hornakova17a.html) |
| Probabilistic multicuts | Distributions over feasible partitions, perturb-and-optimize and uncertainty estimates already exist. Multi-scenario perturbations, a combined heuristic bank and softmax weighting alone do not support a new inference claim. [Kappes et al.](https://arxiv.org/abs/1601.02088) · [Kardoost and Keuper](https://proceedings.mlr.press/v161/kardoost21a.html) |
| Bayesian entity resolution and expected F-score linkage | Partition priors, posterior linkage, Bayes actions and expected F-score maximization are established. Bai, Binette and Reiter (2025) optimize expected F-score under bipartite linkage constraints. Here the move can make arbitrary multiway repairs inside a dirty-ER component. The softmax bank is a restricted heuristic, not an inferred generative posterior. [Marchant et al.](https://arxiv.org/abs/2301.02962) · [Optimal F-score matching](https://doi.org/10.1007/s11222-025-10701-y) · [Flexible record-linkage model](https://academic.oup.com/jrsssc/article/74/4/1100/8046182) |
| TransClean (2025) | The strongest practical overlap is label-efficient post-matching cleanup using transitive predictions, including model estimates on implied pairs. TransClean removes problematic links to improve precision. The implemented GraphCR method compares alternative full local partitions, can restore missed pairs, uses known constraints, and uses the candidate-only graph-wide F1 decision. [TransClean](https://doi.org/10.1109/ACCESS.2025.3632400) |
| 2026 graph refinement, closure-aware evaluation and graph linkage | Alper evolves a global graph with propagation and paid query acquisition. Kernytskyy and Kernytska evaluate decision costs on the transitive closure. Probabilistic linkage with graphs compares community detection algorithms and shows that replacing ordinary closure already improves linkage. These threaten broad claims about graph refinement, transitive utility or the novelty of using uncertainty. They leave the particular no-new-query GraphCR-anchored decision as a narrow experimental contribution. [Alper preprint](https://arxiv.org/abs/2605.25814) · [Closure-cost ER](https://science.lpnu.ua/cds/all-volumes-and-issues/volume-8-number-2-2026/entity-resolution-system-cost-evaluation) · [Probabilistic linkage with graphs preprint](https://arxiv.org/abs/2610.00566) |

The most credible novelty threat is equivalence to expected-F optimization over a constrained multicut proposal set, for which many primitives already exist. To substantiate a contribution, show that the anchored F1 decision or multiway search improves on a budget-matched signed-multicut/MAP control, label-only repair and a TransClean-style comparator where feasible. The review found closely related primitives and applications. It does not establish that no paper has implemented this combination. The robust minimum-of-three rule is a sensitivity heuristic and has no demonstrated incremental scientific benefit in this run.

## 11. Required future experiments

1. Confirm the paired improvement on the frozen version with new seeds and prespecified reporting of all configurations and corpus blocks. Preserve the development/confirmation split and do not revise hyperparameters based on confirmation scores.
2. Obtain the author WDC graph or build a separately registered WDC reconstruction with a held-out evaluation partition and explicit upstream supervision. Archive graph hashes, original-driver fit and intermediate outputs. An instrumented replay with matching code, platform, ordering and oracle rules is the minimal route to exact baseline reproducibility for a chosen graph.
3. Run the small same-input ablation in §6 and retain scored alternatives and operation traces. Profile actual wall time, stage timers, process-tree peak RSS and memory alongside same-worker baseline timing. Keep unsuccessful regions and changes visible.
4. Test on independent corpora with prespecified thresholds or a development-only threshold procedure. Consider cross-component repairs in later work only after the current fixed-bank result has been confirmed.

## Reproduction commands

From the repository root, run the read-only audit against the saved campaign. The digitization JSON is already supplied. To regenerate it first, use a Python environment with PyMuPDF.

```powershell
python research/reports/digitize_graphcr_figure7.py
.\.venv-local\Scripts\python.exe research/reports/audit_partition_refinement.py
```

## 12. Final scientific verdict

| Question | Classification and answer |
|---|---|
| Did the architecture genuinely improve original GraphCR? | **Verified** over the actual paired GraphCR support-repair incumbent in this development run. **Preliminary** as an improvement over all executions of the official algorithm. |
| Did it outperform the actual published research paper? | **Verified** numerically against all 13 Figure 7 bars after vector digitization. **Unsupported** as a strictly like-for-like replicated-paper or superiority claim, especially for WDC. |
| Are all 13 improvements valid? | **Verified** as correctly computed, positive paired F1 changes on complete local inputs at seed 31. WDC remains a reconstructed-input comparison. |
| Was additional ground-truth supervision used? | **Verified** zero additional answers in either refinement arm. **Invalid** to claim 2,000 labels end to end for local WDC because upstream preparation used 1,000 labeled pairs and gold-defined eligibility. |
| Is there leakage or an unfair comparison? | **Verified** no extra-gold path in refinement beyond the shared input graph, predictions and oracle ledger, and the same upstream WDC artifact is held fixed. **Invalid** to read this as untouched-test evidence or overlook WDC’s gold-conditioned input and seed-accounting difference. Exact official execution equivalence remains **Unsupported**. |
| Which component produced the improvement? | **Verified** the full post-GraphCR refinement intervention. **Unsupported** to attribute its gain specifically to multiway proposals, F1 acceptance or label constraints until ablation. |
| Does robustness provide meaningful additional value? | **Unsupported** for incremental F1. It trades some harmful edits against some beneficial ones and averages +0.00166 pp over the single-model rule. |
| Is it computationally practical? | **Verified** on this local campaign. Robust refinement adds about 1.33% of the recorded common-path time. Exact peak RAM and controlled speedup are **Unsupported**. |
| Is it potentially publication-worthy? | **Preliminary.** The paired effect is credible, inexpensive and mechanistically interpretable. The original contribution must withstand simple competing refinements, controlled ablations and independent replication. |
| What remains to be proven? | **Unsupported** today are independent replication, holdout generalization, exact authors’ WDC reproduction, a distinct contribution over closest algorithms and a calibrated uncertainty claim. |
| How can it improve further? | **Preliminary.** Explore budget-constrained cross-region links because most remaining FNs are outside the repair scope. Inside regions, diagnose rejected and harmful candidates before adding complexity. |
