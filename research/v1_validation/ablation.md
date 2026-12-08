# Prespecified V1 ablations

The exact replay population comprises 13 graphs × 3 repeated-evaluation seeds. These are 39 paired graph-seed jobs and 156 new downstream partitions. A0 is the original GraphCR incumbent. A1 is full robust V1 and A2 is the original single-model decision criterion, which uses the central model's expectation after constructing the same three-model bank and truth draws. Replaying A1 and A2 against the original memberships checks the replay engine. Their independently validated historical values remain the paired controls.

Seed 31 is development evidence. Its frozen archive contains the original GraphCR, robust V1 and single-model memberships, purchased labels and summaries, but omits the original fitted Random Forest, retained-edge probabilities, region ordering and complete bank. The alternative-classifier and MiniLM studies used refits, which do not establish equivalence to the original seed-31 regional checkpoints. Seed 31 contributes existing A0–A2 evidence only until the original regional inputs are recovered or an exact reconstruction passes compatibility checks. A fixed-label refit with changed feature probabilities would estimate a different experiment.

Every arm uses the same filtered regions, incumbent, regional oracle labels, three evidence models, simulated truth partitions and samples, frozen sweep limit and deterministic tie-breaking. Only A4 changes eligible action candidates. Only A6 changes which regions receive action evaluations. Restrictions on must-link blocks, cannot-links and connectedness are preserved in generated alternatives. The frozen GraphCR incumbent remains an explicit candidate, including its historical constraint exceptions.

| Arm | Intervention | Interpretation |
|---|---|---|
| A3 | Score expected pair classification-accuracy gain as \( (2\Delta TP-\Delta P)/U \), where \(U\) is the fixed count of unordered within-component pairs. Rank by worst-model mean and retain the numeric acceptance threshold. | Equivalent to reducing expected symmetric pair disagreement. The common denominator is fixed and cross-component pairs are immovable. The numeric threshold has the same fractional scale but a different practical meaning for the two utilities. |
| A4 | Above the frozen exact-search limit, replace its multistart action bank with constrained one-block relocations from the incumbent and the singleton start candidate. Rank proposals by the central model's signed local score. | Isolates the value of action generation conditional on the original simulated truth support. It does not remove the original search from evidence generation. The local bank is capped at the original unique action count and may contain fewer alternatives when connectivity normalization produces duplicates. |
| A5 | Rank by the original worst-model paired expected F1 gain. For that top-ranked action only, apply the threshold to the mean gain across models. | Changes the acceptance criterion without changing the ranker. A2 uses the central evidence model for both ranking and acceptance. |
| A6 | Sample from eligible regions by a deterministic hash of seed and record IDs, matching the reference counts stratified by exact bank size, incumbent bank inclusion and logarithmic region size. | Matches region count and nominal candidate slots, while preserving sweep order. Realized evaluations can differ through early convergence. Strata in which V1 already selects every eligible region cannot contribute to the contrast. |

The unit of analysis is the paired graph-seed job. Summaries should report seed 31 and seeds 41/59/71 separately, group by corpus and configuration, and avoid treating thresholds or seeds as independent datasets. In addition to pairwise metrics, report evaluated candidates, selection changes, accepted/rejected actions and exact gold-based benefit classifications after inference.

## Replay

Run from a checkout containing frozen V1 source hashes. When archives are held elsewhere, set GRAPHCR_ARTIFACT_ROOT to the retained root. The checkout and retained root may be separate.

    python research/v1_validation/test_ablation.py
    python research/v1_validation/ablation.py list
    python research/v1_validation/ablation.py run wdc_-1_41 --out tmp/v1-ablation

Each graph uses one worker and shares the cached region inputs, partition bank and simulated truths across arms. Outputs include independently recomputed pairwise counts, exact post-hoc edit effects, wall/CPU time and process peak RSS. The peak includes load, audit and writing. It is not a per-arm estimate. Workers make zero new oracle queries. Artifacts are written atomically to the graph directory. Each output retains the original graph, config, checkpoint, oracle and source hashes.
