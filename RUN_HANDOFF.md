# GraphCR local execution handoff

## Active Google Cloud campaign

The primary campaign migrated to the existing `graphcr-worker` VM and is running persistently under `graphcr-cloud.service` with 12 single-threaded experiment workers. At launch verification it had scheduler PID `30340`, 103 completed canonical experiments, 939 queued, 12 active and zero failures. The Windows campaign remains paused and must not be resumed while cloud ownership is active.

Full status, numerical-discrepancy record, cost/ETA, monitoring, pause, resume and synchronization commands are in `CLOUD_RUN_HANDOFF.md`.

## Paused local campaign

- Status: `paused_resumable`; no scheduler or experiment worker processes are running.
- Last scheduler PID: `11568` (exited normally after draining active experiments)
- Saved at pause: 94 completed canonical experiments, 960 queued, zero failures.
- Launch time: 2026-12-07 03:56 IST (approximately)
- Worker policy: up to eight experiment workers; inner Random Forest/joblib/OMP/MKL/OpenBLAS threads fixed to one.
- Memory policy: physical-memory-aware admission, 1.5 GiB hard reserve, at most two Dexter C0 experiments, no nested parallelism.
- Command:

```powershell
./.venv-local/Scripts/python.exe scripts/run_local_campaign.py --workers 8 --max-c0-workers 2 --prioritize-c0 --reserve-gb 1.5 --resume
```

- Progress: `results/local/progress.json`
- Scheduler stdout: `logs/local_campaign_scheduler.out.log`
- Scheduler stderr: `logs/local_campaign_scheduler.err.log`
- Per-experiment logs: `logs/local/<canonical-experiment-id>.log`
- Atomic result shards: `results/local/shards/<canonical-experiment-id>.json`
- Legacy artifacts: `results/local/legacy/`
- Canonical manifest: `configs/experiment_manifest_audited.yaml`
- Local/Kaggle ownership map: `configs/execution_assignments.json`

At verification, six local benchmark configurations were already complete, one experiment was active, and 1,047 GraphCR configurations were queued. The eight previously completed Kaggle configurations are marked complete in the audited manifest and are not submitted locally.

## Resume after a stop or reboot

Confirm no scheduler is running. Then use the same command:

```powershell
./.venv-local/Scripts/python.exe scripts/run_local_campaign.py --workers 8 --max-c0-workers 2 --prioritize-c0 --reserve-gb 1.5 --resume
```

Completed atomic shards are discovered automatically. An experiment is not skipped unless its shard exists and has `execution_status: completed`.

To relaunch hidden from PowerShell:

```powershell
$out = 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction\logs\local_campaign_scheduler.out.log'
$err = 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction\logs\local_campaign_scheduler.err.log'
Start-Process -FilePath 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction\.venv-local\Scripts\python.exe' -ArgumentList @('scripts\run_local_campaign.py','--workers','8','--max-c0-workers','2','--prioritize-c0','--reserve-gb','1.5','--resume') -WorkingDirectory 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction' -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden
```

To request a future graceful pause, run:

```powershell
./.venv-local/Scripts/python.exe scripts/pause_local_campaign.py
```

The scheduler stops admitting work, lets active experiments finish, saves their atomic shards, and exits with `paused_resumable`.

## Measured benchmark decision

- Exact CPU: Intel Core i5-13500HX, 14 physical cores / 20 logical processors (not i5-14500HX).
- RAM: 15.73 GiB visible physical memory.
- GPU: NVIDIA RTX 4050 Laptop GPU, 6 GiB; GraphCR workload is CPU-bound.
- WDC budget 1000: 34.45 s, 0.21 GiB peak worker RAM.
- Dexter C50 budget 1000: 59.95 s, 0.52 GiB.
- Dexter C100 budget 1000: 54.72 s, 0.48 GiB.
- MusicBrainz budget 1000: 87.97 s, 0.67 GiB.
- Dexter C0 budget 500: 199.13 s, 1.67 GiB.
- One-worker throughput on WDC: 95.9 experiments/hour.
- Two-worker mixed throughput: 113.0 experiments/hour, but peak system RAM reached 15.18/15.73 GiB.
- Four-worker trial drove free physical memory to about 0.39 GiB and was stopped. Four and twelve workers were rejected by the physical-memory safety rule.
- Recommended launch setting under the measured desktop load: one worker.
- CPU temperature and CPU throttling telemetry were not exposed by the available ACPI/WMI sensors. GPU temperature remained at or below 41 C during recorded batches.

Full measurements: `results/benchmarks/local_worker_benchmark.json`.

## Runtime estimate

The measured single-worker estimate for the 1,048 GraphCR configurations remaining after benchmark outputs is about 61.97 hours (2.58 days continuously). Dataset estimates are:

- Dexter C0: 40.55 h
- Dexter C50: 6.02 h
- Dexter C100: 5.50 h
- MusicBrainz: 8.80 h
- WDC: 1.11 h

These estimates scale measured full-dataset timings by labeling budget and intentionally do not assume core-linear speedup. Details by paper group are in `results/benchmarks/remaining_runtime_estimate.json`.

## Numerical consistency

The identical WDC/bootstrap/budget-2000/seed-31 configuration was run on Kaggle and locally. TP, FN, and recall are identical. Local FP differs by one (12 versus 13), and absolute F1 difference is `0.00006395`, consistent with the different dependency stacks (local paper-era stack versus Kaggle's newer stack).

## Scope and blockers

- Original logical rows: 2,207.
- Canonical unique rows after duplicate removal: 1,817.
- Scientifically duplicate rows removed: 390.
- Duplicate families cover the perfect-oracle values repeated across Figures 5, 6, 7, 9 and Table 5.
- Eight Kaggle configurations were already complete before migration.
- 468 rows remain blocked because four of the eight Section 5.2 feature combinations are not defined in the paper or public source.
- 195 CLIP/MSCD rows remain blocked because an official implementation was not released.
- Proprietary LLM experiments remain excluded from the zero-cost scope.
- The active campaign covers all 1,054 pending canonical GraphCR configurations; 78 error-louvain baseline rows require separate baseline-runner integration, E01 dataset checks are already validated, and E06 is a postprocessing/statistical-analysis step.

Do not invent unpublished feature definitions or substitute unofficial CLIP/MSCD code and call it a faithful reproduction.

### Cloud full-paper follow-up (2026-12-07)

The cloud campaign now has an autonomous paper follow-up rather than stopping at the GraphCR-only subset. The exact 490-row difference is 390 scientific duplicates, 8 Kaggle-completed configurations, 13 E01 validations, 78 official Louvain baseline configurations, and 1 E06 analysis task. The E01 checks have been materialized as canonical validation shards; the 78 baselines are assigned to `graphcr-paper-followup.service` and begin only after the active GraphCR campaign succeeds. E06/output generation follows those baselines and explicitly marks Figure 8 partial while CLIP/MSCD remain unavailable.

Automatic safe shutdown is armed through `graphcr-deadline-finalize.timer` and the success chain `graphcr-cloud.service` -> `graphcr-paper-followup.service` -> `graphcr-finalize.service`. The finalizer validates and flushes shards/checkpoints/logs before `systemctl poweroff`; it preserves the VM and disk and refuses to power off on validation failure. See `CLOUD_RUN_HANDOFF.md`, `results/cloud/shutdown_verification.json`, and `reports/FULL_REPRODUCTION_COVERAGE.md`.

## Kaggle secondary execution

Kaggle currently owns zero pending canonical IDs. To reserve a disjoint set, put one canonical ID per line in a file and regenerate assignments:

```powershell
./.venv-local/Scripts/python.exe scripts/plan_hybrid_execution.py --kaggle-ids configs/kaggle_ids.txt
```

Pause/restart the local scheduler after changing ownership so it reloads the assignment map. Configuration hashes, seeds, input checksums, implementation version, and execution hardware are recorded per result.

## User follow-up

Notify Codex when `results/local/progress.json` reports `complete`, `complete_with_failures`, or `blocked_insufficient_physical_memory`, or when the scheduler stops unexpectedly. Ask: `Resume the GraphCR reproduction from RUN_HANDOFF.md and results/local/progress.json; validate completed shards, repair failures, run remaining baseline/postprocessing work, and generate the paper tables and figures.`
