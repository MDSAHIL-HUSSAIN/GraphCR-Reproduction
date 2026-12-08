# GraphCR research index

| Investigation | Source and results |
|---|---|
| Original reproduction and deviations | [Manifest](configs/experiment_manifest.yaml), [coverage](reports/FULL_REPRODUCTION_COVERAGE.md), [cloud audit](results/cloud_reproduction_archive/reproduction_audit.json), [paper comparison](results/cloud_reproduction_archive/figure7_comparison.csv), [WDC reconstruction](docs/DATASET_DOCUMENTATION.md) |
| Frozen V1 methodology and implementation | [Method](research/PARTITION_REFINEMENT.md), [implementation](research/partition_refinement.py), [configuration](research/configs/partition_refinement.json), [release manifest](research/releases/GraphCR-Refinement-v1.0/RELEASE_MANIFEST.json), [development audit](research/reports/COMPLETE_SCIENTIFIC_VALIDATION.md), [repeated-seed results](research/confirmation_runs/confirmation_analysis.md) |
| Early Impact GraphCR | [Implementation](research/impact_graphcr.py), [initial evaluation](research/reports/INITIAL_EVALUATION.md), [failure analysis](research/reports/FAILURE_CASE_ANALYSIS.md) |
| V2 cross-component recovery and typed verifier | [Feasibility analysis and MusicBrainz replay](research/reports/GRAPHCR_V2_FEASIBILITY_DIAGNOSIS.md), [controlled verifier evaluation](research/reports/GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.md) |
| Counterfactual Partition-Aware Active Learning | [Verified comparison](research/active_acquisition/cloud_retrieved/verified_comparison.csv) |
| Fixed-ledger CatBoost, LightGBM and Extra Trees | [Comparison](research/classifier_replacement/cloud_retrieved/cloud_runs/comparison.csv), [scientific report](research/classifier_replacement/cloud_retrieved/cloud_runs/scientific_report.json) |
| Budget-matched direct oracle verification, expanded candidates and adaptive scheduling | [Candidate validation](research/budgeted_verification/EXPANDED_CANDIDATE_VALIDATION.md), [adaptive scheduler](research/budgeted_verification/adaptive/README.md) |
| Character TF-IDF and MiniLM edge evidence | [Protocol and five-configuration pilot](research/text_edge_evidence/README.md) |

The [artifact manifest](ARTIFACT_MANIFEST.json) maps each preserved file to a content ID, checksum, size and retrieval instructions. The [dataset manifest](DATASET_MANIFEST.json) records source URLs, prepared graph hashes and supervision.

## V1 validation

- [Component ablation study](research/reports/V1_COMPLETE_ABLATION_STUDY.md) and [per-configuration metrics](research/reports/V1_COMPLETE_ABLATION_STUDY.csv).
- [Ablation methodology and exact input requirements](research/v1_validation/ablation.md).
