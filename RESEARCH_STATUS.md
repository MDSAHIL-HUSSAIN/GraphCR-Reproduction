# Research status

GraphCR-anchored probabilistic partition refinement V1.0 is the fixed research baseline. In the 39 paired evaluations with seeds 41, 59 and 71, unweighted mean configuration-level pairwise micro-F1 rose from 90.0157% to 91.0542% (+1.0385 percentage points, 39 wins). Seed 31 is development evidence and is reported separately. V1 used zero additional downstream oracle queries. WDC uses a reconstructed graph, 1,000 upstream labels and gold-conditioned eligibility.

The [research index](RESEARCH_INDEX.md) records historical investigations, including negative results. See the [registry](EXPERIMENT_REGISTRY.md) for planned validation and the [reproduction guide](REPRODUCIBILITY.md) for artifact access.

## V1 ablation results

The [component ablation report](research/reports/V1_COMPLETE_ABLATION_STUDY.md) covers 39 exact frozen graph-and-seed replays with 156 new and independently scored partitions. The proposal-generation control showed the largest measured loss. See the report for paired precision, recall, individual regressions, and the archived seed-31 limitation.

## Remaining frozen V1 validation

The cached sensitivity campaign and the independent benchmark campaign have separate frozen manifests and result branches. See [execution, progress and artifact retrieval](RESEARCH_HANDOFF.md). The original ablation study is reused.

## Sensitivity results

Audited 156 of 156 frozen-input trials. See [sensitivity results](research/reports/V1_HYPERPARAMETER_SENSITIVITY.md).
