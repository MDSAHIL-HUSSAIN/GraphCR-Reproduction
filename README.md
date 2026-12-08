# GraphCR Zero-Cost Reproduction

This repository reproduces the zero-cost, perfect-oracle portions of *Graph Metrics-driven Record Cluster Repair meets LLM-based active learning* (Christen et al., ACM JDIQ 17(2), Article 7, June 2025; DOI: 10.1145/3735511).

## Status

Preparation is manifest-driven and never treats implemented code as a completed experiment. The public source is preserved unchanged under `original_source/graphCR` at commit `68c0df6c774b2ff08edc9ae2491301deb00cc583`; narrowly instrumented portability changes live separately under `vendor/graphCR`. Long-running results must exist in `results/raw` and be recorded in `run_state.json` before coverage is counted as complete.

## Quick start

```powershell
./environment/setup.ps1
./.venv/Scripts/python.exe scripts/generate_manifest.py
./.venv/Scripts/python.exe scripts/validate_datasets.py
./.venv/Scripts/python.exe run_all.py --config configs/experiment_manifest.yaml --resume --group E03
```

Use `--batch-count N --batch-index I` to partition deterministic independent batches. Use `--smoke --max-experiments 1` only for compatibility verification; smoke results are not publication results.

## Data

- Dexter C0/C50/C100 are the author-provided prepared similarity graphs from the Availability-section Dropbox folder.
- MusicBrainz graphs are distributed with the official repository.
- WDC feature vectors and sources come from the Almser benchmark URL cited in Section 5.1.2. `scripts/prepare_wdc.py` implements the documented 1000-label, k=50, iteration-20, 3-fold calibrated Random Forest construction because the ready-made WDC graph is not in the public repository.

Immutable downloads and raw files are kept outside version control. Checksums and graph statistics are emitted by the validation scripts.

## Experiment coverage

`configs/experiment_manifest.yaml` is the single source of truth. It enumerates E01-E08, individual repetitions, seeds, inputs, budgets, noise ratios, oracle, strategy, expected outputs, status, and configuration hashes. Proprietary LLM calls and paid services are excluded. Published LLM values may only appear under `results/published_reference`.

## Kaggle

The seven notebooks under `notebooks/` divide the workload by scientific group. Kaggle uses CPU only. The current documented limit is 12 hours per CPU run, 4 CPU cores, about 30 GB RAM, and 20 GB persisted `/kaggle/working`; batches are hash-partitioned accordingly. See `docs/KAGGLE_EXECUTION_GUIDE.md` and `RUN_HANDOFF.md`.

## Reproducibility boundary

Four Section 5.2 feature combinations are absent from the paper, repository, and Git history. The public repository also lacks CLIP and MSCD source. These rows are explicitly blocked rather than invented. The baseline cannot be declared complete until those methodological artifacts are recovered or a documented independent reimplementation is validated.

## Frozen V1 and ongoing validation

The primary research contribution is GraphCR-anchored probabilistic partition refinement V1.0. See the [research status](RESEARCH_STATUS.md), [research index](RESEARCH_INDEX.md), [experiment registry](EXPERIMENT_REGISTRY.md), and [reproducibility guide](REPRODUCIBILITY.md). The frozen upstream and instrumented code trees are available through the documented source and retained-workspace retrieval instructions.
