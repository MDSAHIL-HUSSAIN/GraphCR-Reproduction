# Reproduction Limitations

- Four Section 5.2 feature combinations are unpublished and absent from all 12 public Git commits. Their manifest rows are blocked instead of guessed.
- CLIP and MSCD source are not in the GraphCR repository. Those rows remain blocked pending verified implementations or separately reviewed mathematical reimplementations.
- No provenance-verifiable cached proprietary LLM labels were found in the repository. GPT-3.5 Turbo, GPT-4, Claude 3 Opus, and proprietary fine-tuning are excluded by the zero-cost constraint; paper values are references only.
- WDC is independently reconstructed from source features, because a ready author graph is unavailable.
- Original experiment seeds beyond the hard-coded NumPy seed 31 are unpublished. Seeds 41 and 59 are declared fixed replacements.
- Python 3.10 and scikit-learn 1.1.2 are not natively available in the current/Kaggle environment. The compatibility environment uses Python 3.11, scikit-learn 1.3.2, and NetworkX 2.8.8; behavior is checked by graph-statistic and smoke tests before full execution.
- The repository has no license file; data and code provenance are documented without asserting an unverified license.
