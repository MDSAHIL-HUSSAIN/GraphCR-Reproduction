# GraphCR V2.2 shared verifier

This experimental module uses frozen V1 fragments and the existing V2 recovery implementation. Dataset names are used for reporting and locating the frozen benchmark inputs. One source-field allowlist, verifier, abstention policy, and retrieval configuration apply to every input.

Allowed source fields map to typed slots for text, identifiers and measurements. Conflicting aliases within a slot are withheld. Record IDs are used to align the input graph and partition. Neither IDs nor entity labels enter matching features. The run reads unrestricted truth only after inference, for independent scoring and diagnostics. WDC retains the fixed reconstructed-graph caveat, including gold-conditioned eligibility and upstream supervision.

The verifier is fitted per graph and seed on its frozen 2,000-label ledger. Grouped validation estimates ledger performance where feasible. It does not establish calibration on disconnected pairs. Positive-ledger neighborhood support and a shared corroboration policy control abstention. The candidate origin determines how much corroboration is required. A missing or abstained score contributes zero while the full implied pair remains in the denominator. The recovery implementation is imported directly from the original V2 module.

The three development modes answer separate questions.

| Mode | Candidate and evidence changes |
|---|---|
| fixed | Original V2 candidate IDs and verification windows, with shared verification |
| record | Shared record text, typed identifiers and discarded-edge retrieval with shared verification |
| fragment | The record mode plus one representative query per V1 fragment, limited to distinct target fragments |

The fragment view only nominates candidates. Verification covers the complete Cartesian product of the original V1 fragments within the frozen V2 budgets. The fitted verifier and evidence bank are shared across all recovery arms requested for a job. Cached result receipts include file hashes and frozen input identities. Use a new output directory for a changed protocol or implementation.

```powershell
.venv/Scripts/python.exe -B -m unittest discover -s research/v2_shared -v
.venv/Scripts/python.exe -B research/v2_shared/experiment.py --mode fixed --workers 4
.venv/Scripts/python.exe -B research/v2_shared/experiment.py --mode record --workers 4
.venv/Scripts/python.exe -B research/v2_shared/experiment.py --mode fragment --workers 4
.venv/Scripts/python.exe -B research/v2_shared/summarize.py
```

After a passing development gate and an authorized VM deadline and budget, the same runner accepts `--seed 41`, `--seed 59`, or `--seed 71`, with `--mode fragment --arms all`. The fixed mode is specific to the original seed-31 evidence windows. The run command uses local worker processes and can also be invoked for a single frozen graph with `--job`. This module does not start cloud resources.

Each job writes compressed evidence, partitions, fitted verifier parameters, per-arm merge traces, and a result receipt. The summary treats seed 31 as development and checks the continuation thresholds in `protocol.json`. A claim across all variants additionally requires a positive mean gain in each variant. Repeated seeds on the same benchmarks measure variation on known inputs.

