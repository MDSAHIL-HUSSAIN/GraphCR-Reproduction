# GraphCR Reproduction Report

## 1. Executive Summary

This report is generated from the experiment manifest and durable run state. It does not claim execution for experiments whose result artifacts are absent.

## 2. Coverage

| Group | Planned | Completed | Failed | Blocked | Pending |
|---|---:|---:|---:|---:|---:|
| E01 | 13 | 0 | 0 | 0 | 13 |
| E02 | 936 | 0 | 0 | 468 | 468 |
| E03 | 234 | 0 | 0 | 0 | 234 |
| E04F6 | 117 | 0 | 0 | 0 | 117 |
| E04T4 | 9 | 0 | 0 | 0 | 9 |
| E05 | 390 | 0 | 0 | 195 | 195 |
| E06 | 1 | 0 | 0 | 0 | 1 |
| E07 | 468 | 0 | 0 | 0 | 468 |
| E08 | 39 | 0 | 0 | 0 | 39 |

## 3. Scientific Scope

The zero-cost baseline uses only the perfect ground-truth oracle. Published GPT-3.5 Turbo, GPT-4, Claude 3 Opus, and proprietary fine-tuning results are reference-only and excluded unless provenance-verifiable cached predictions are found.

## 4. Current Limitations

- Four of eight Section 5.2 feature combinations are not present in the paper, public repository, or its Git history.
- CLIP and MSCD implementations are not included in the public GraphCR repository; their manifest rows remain blocked pending verified original code.
- The WDC graph is independently reconstructed from the paper protocol because the public repository does not provide it.
- Final statistical conclusions and Figures 4-9 remain pending until all applicable executions are validated.
