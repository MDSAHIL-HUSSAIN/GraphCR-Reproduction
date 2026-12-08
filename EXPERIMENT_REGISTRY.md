# Experiment registry

| Stream | Coverage | State and evidence |
|---|---|---|
| Original reproduction | E01–E08 | [Canonical audit](results/audits/full_scope_audit.json) |
| Frozen V1 development | 13 configurations × seed 31 | [Verified](research/reports/COMPLETE_SCIENTIFIC_VALIDATION.json) |
| Frozen V1 repeated-seed evaluation | 13 × seeds 41, 59, 71 | [Verified](research/confirmation_runs/confirmation_analysis.json) |
| Historical architecture investigations | See individual protocols | [Index](RESEARCH_INDEX.md) |
| New V1 validation | Ablations, sensitivity, independent benchmark and efficiency | Pending prespecification and input verification |

Each new job records the experiment ID, code commit, config digest, input digests, execution environment, stage, output digest, and independent audit state. A0 and A1 reuse the verified original and robust partitions. A2 reuses the saved single-model arm. Four distinct interventions over all 52 graph-and-seed combinations would add 208 downstream evaluations if replay compatibility is established for all inputs. Sensitivity, new benchmark and timing counts are prespecified separately. Independent benchmark arms share one learning run per graph and seed.

## Execution preparation

The historical campaign authorization reused for V1 validation is at most USD 16.39 in compute with shutdown by 2026-12-09 13:52:30 IST. The GCE instance was checked read-only and was TERMINATED. The external artifact restore, source freeze and runtime checks precede paid execution.

Local work covers inventory, provenance verification, cached replay acceptance, tests and report aggregation. Cloud execution is intended for verified downstream validation and independent benchmark training. The 52 original incumbent and V1 jobs and their single-model comparators are already available as baseline evidence. The 39 repeated-seed bundles retain richer intermediates than the 13 development bundles. Where reconstruction is required, the original saved training rows and query ledgers are the compatibility reference. No repeat of active learning is planned for historical configurations.

Google Cloud lists regional custom VM rates at https://cloud.google.com/products/compute/pricing/general-purpose. Use the prior conservative planning rate of USD 0.683025 per hour until the exact instance SKU and throughput are confirmed. At that planning rate USD 16.39 covers approximately 24 VM-hours before ancillary charges. The calendar deadline may bind earlier. Campaign duration is not yet measured.

## Completed exact V1 component replays

Seeds 41, 59 and 71 span 39 compatible cached inputs, 156 independently scored new partitions across A3–A6, and A0–A2 comparators. All 39 jobs completed. There were no new oracle queries. Seed 31 is missing the exact archived edge probabilities and regional state, so its 52 matched variants remain blocked. The compact report and the raw partitions are linked by checksum in the artifact registry.

Reproduce the comparisons from retained inputs with:

\`\`\`powershell
& ./.venv-local/Scripts/python.exe -m research.v1_validation.run_cached_ablations --out research/v1_validation/results/ablation --slots 4
& ./.venv-local/Scripts/python.exe -m research.v1_validation.summarize_ablations --out research/v1_validation/results/ablation
\`\`\`
