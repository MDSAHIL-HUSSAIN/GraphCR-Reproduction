# Full GraphCR reproduction coverage audit

## Reconciliation

- 2,207 logical non-proprietary manifest rows: 1,544 originally runnable and 663 blocked.
- 1,817 canonical unique configurations after removing 390 scientifically identical cross-section duplicates.
- 1,154 canonical executable tasks, including E01 validation, official Louvain baselines and E06 postprocessing.
- 1,628 canonical configurations are paper-required (965 executable and 663 blocked); 189 runnable Figure 9 configurations are expanded-only C50/C100/WDC noise tests.
- The 1,054 campaign scope is GraphCR canonical work not already completed on Kaggle.
- The 490-row difference is exactly 390 duplicates + 8 Kaggle-completed + 13 E01 + 78 Louvain + 1 E06.

## Verified execution state

- Completed with valid atomic shards: 125.
- Completed pre-existing Kaggle configurations: 8.
- Running: 12.
- Queued (GraphCR plus official follow-up): 1008.
- Postprocessing pending: 1.
- Blocked: 663.
- Refreshed non-blocking estimate: 6.70 hours and $4.57 before credits, disk and tax.

## Autonomous completion

- `graphcr-cloud.service` chains to `graphcr-paper-followup.service`, then `graphcr-finalize.service`.
- A persistent deadline timer invokes the same finalizer at the authorized deadline.
- The finalizer validates shards/hashes, flushes checkpoints/progress/logs, writes final summaries, and powers off without deleting the VM or disk.
- Dry-run validation found 124 valid completed shards and no validation issues; shutdown was not triggered.

## Blocked configurations

- 468: unpublished f05-f08 feature definitions; no scientifically defensible execution can be created.
- 39 CLIP: official FAMER code exists, but a GraphCR-compatible adapter/equivalence validation is not published; retained as an integration blocker.
- 156 MSCD-AP/S/C/A-Link: papers and pseudocode exist, but no author-released implementation was found; unofficial substitutes are not used.

## Paper coverage

- Table 2 / Table 3 / Appendix A: E01 dataset/linkage validation complete; published summary values mapped.
- Figure 4: E02 GraphCR feature combinations f01-f04 runnable; f05-f08 blocked because definitions are unpublished.
- Figure 5: E03 bootstrap and bootstrap-ext GraphCR configurations scheduled.
- Table 4: Perfect-oracle GraphCR portion scheduled; proprietary LLM oracle values are reference-only.
- Figure 6: Perfect-oracle GraphCR portion scheduled; GPT-3.5 base/fine-tuned arms excluded without released labels/models.
- Figure 7: GraphCR scheduled; official err-louvain variants queued as follow-up; CLIP integration unverified; MSCD implementations unavailable.
- Figure 8: E06 Bayesian decision matrix remains partial until all Figure 7 methods are reproducible.
- Figure 9: E07 noise experiments scheduled for all expanded datasets; paper display focuses on MusicBrainz and Dexter C0.
- Table 5: E08 budget-2000 runtime configurations scheduled for all 13 graphs.

## Remaining limitations

- The original three random seeds are unpublished; 31, 41 and 59 are declared deterministic replacements.
- WDC was reconstructed from the published linkage protocol and public ALMSER features.
- Cross-platform GraphCR numerical differences, including the material MusicBrainz difference, remain documented.
- A complete Figure 8 cannot be claimed while CLIP/MSCD rows remain blocked.
