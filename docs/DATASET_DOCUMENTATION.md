# Dataset Documentation

## Sources

- Dexter C0, C50, C100: author Availability Dropbox folder; downloaded as `DEXTER.zip` (SHA-256 `3171d39bacdbc29e84ed629054c392c23ba691532a0a0e0cc7f20b92cd11ec6c`).
- MusicBrainz: official repository `test_data/DS2-MusicBrainz` at commit `68c0df6c774b2ff08edc9ae2491301deb00cc583`.
- WDC: Almser `benchmark_tasks.zip` (SHA-256 `1ba98499c8e60478c11d9dca4f8bd4e8dcb3ee3e265f9d7362b23303d9c28791`).
- Paper PDF: SHA-256 `09f66b0dd0bb3ca2a558c89b83c194d18dd83757736213ebcf3dba417f368077`.

The public artifacts do not include explicit license files. Redistribution remains restricted to what the original sources permit; Kaggle datasets are private.

## Graphs

Dexter thresholds are 0.3, 0.5, 0.7 for each of C0/C50/C100. MusicBrainz thresholds are 0.35, 0.40, 0.45. WDC uses `-1` to denote no post-probability similarity threshold. `scripts/validate_datasets.py` writes per-file checksums, record/source/edge/component counts, similarity range, ground-truth pairs, and initial precision/recall/micro-F1.

## WDC reconstruction

The exact ready graph was not found. `scripts/prepare_wdc.py` uses the four hard-drive sources, all six pair feature files, a perfect-oracle budget of 1000, 50 bootstrap models, 20 labels per iteration, and a 3-fold calibrated Random Forest. Its output is explicitly labeled `independently_reimplemented_from_paper_protocol`; it must not be called an exact author artifact.
