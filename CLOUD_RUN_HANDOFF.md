# GraphCR Google Cloud execution handoff

## Final autonomous-state handoff (2026-12-07)

- Do not restart the active `graphcr-cloud.service`; its verified launch PID is `30340` and the campaign remains resumable from atomic shards.
- Current canonical audit: 125 valid completed shards, 8 pre-existing Kaggle results, 12 running, 1,008 queued, 1 E06 postprocessing task pending, 663 blocked, and zero reported failures in the scheduler snapshot.
- All 78 `err_louvain`/`err_louvain_sim` experiments are assigned to `cloud_followup_baseline`. The 13 E01 validations are materialized/assigned, and the single E06 task is assigned to `cloud_postprocess`.
- Success chain: `graphcr-cloud.service` -> `graphcr-paper-followup.service` -> `graphcr-finalize.service`. The follow-up runs E01 materialization, all Louvain baselines, final CSV/JSON aggregation, paper figures/tables, the E06 eligibility analysis, and the refreshed coverage audit.
- Deadline chain: persistent `graphcr-deadline-finalize.timer` -> `graphcr-finalize.service`. The finalizer stops admission at the authorized deadline, drains active atomic work, validates hashes/shards, flushes checkpoints/progress/logs, writes final summaries, and powers off. It refuses success-path shutdown if validation fails.
- Shutdown is `systemctl poweroff`, never resource deletion. The VM and boot persistent disk, repository, result shards, checkpoints and logs remain preserved.
- The 663 unresolved rows are documented individually in `results/audits/row_level_scope_audit.csv` and by category in `results/audits/full_scope_audit.json`: 468 unpublished f05-f08 definitions, 39 unverified CLIP integration rows, and 156 MSCD rows without an official implementation.

One-command monitoring (read-only):

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl is-active graphcr-cloud.service graphcr-deadline-finalize.timer; cd /home/sahil/GraphCR-Reproduction && jq '{status,completed:(.completed|length),queued,active:((.running|length)+(.external_running|length)),failed:(.failed|length),available_memory_gb}' results/cloud/progress.json"
```

Recovery after an unexpected service exit (does not repeat valid shards):

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl start graphcr-cloud.service"
```

If the main campaign completed but the follow-up did not start:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl start graphcr-paper-followup.service"
```

Inspect logs and final summaries:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo journalctl -u graphcr-cloud.service -u graphcr-paper-followup.service -u graphcr-finalize.service -n 100 --no-pager; ls -l /home/sahil/GraphCR-Reproduction/results/cloud/final_execution_summary.json /home/sahil/GraphCR-Reproduction/results/cloud/FINAL_EXECUTION_SUMMARY.md 2>/dev/null || true"
```

## Live campaign

- VM: `graphcr-worker`, zone `us-central1-a`, project `graphcr-reproduction`.
- Repository: `/home/sahil/GraphCR-Reproduction`.
- Service: `graphcr-cloud.service`, enabled and `active (running)`.
- Scheduler PID at launch verification: `30340`.
- Launch: 2026-12-07 12:59 IST (07:29 UTC).
- Authorized deadline: 2026-12-08 12:59 IST; admission drains 30 minutes earlier.
- Policy: 12 total experiment workers, one thread per worker, 6 GiB physical-memory reserve, no swap or nested parallelism.
- Inner limits: Random Forest/joblib, OMP, MKL, OpenBLAS and NumExpr are all one thread.
- Determinism: `PYTHONHASHSEED=0`, paper seed/configuration hashes preserved.
- Ownership: pending canonical GraphCR IDs are `cloud`; the Windows campaign remains paused.

## Automatic completion and deadline handling

- `graphcr-cloud.service` remains the live GraphCR scheduler and has not been restarted; its verified main PID is `30340`.
- On successful GraphCR completion, systemd starts `graphcr-paper-followup.service`. That service materializes the 13 verified E01 checks, runs the 78 official err-louvain/err-louvain-sim configurations with 12 dynamic single-thread workers, generates reproducible outputs, and refreshes the full-scope audit.
- A successful follow-up starts `graphcr-finalize.service`. Separately, the persistent `graphcr-deadline-finalize.timer` invokes the same finalizer at `2026-12-08 07:29:10 UTC` (`12:59:10 IST`).
- At the deadline, the finalizer stops new admissions, allows active atomic work to drain, validates canonical hashes and completed shards, flushes progress/logs with `fsync`/`sync`, writes `results/cloud/final_execution_summary.json` and `FINAL_EXECUTION_SUMMARY.md`, and powers off the instance.
- The finalizer uses `systemctl poweroff`; it never deletes the instance or persistent disk. Validation failure leaves the VM running for repair rather than risking an unsafe shutdown.
- Dry-run verification is recorded in `results/cloud/shutdown_verification.json`: 124 valid completed shards, no duplicate/hash/missing-shard issues, and `shutdown_will_execute=false` while the campaign is active.

Verify without triggering shutdown:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl show graphcr-cloud.service -p MainPID -p OnSuccess; sudo systemctl show graphcr-paper-followup.service -p ActiveState -p OnSuccess; sudo systemctl list-timers graphcr-deadline-finalize.timer --no-pager; cd /home/sahil/GraphCR-Reproduction && sudo .venv-cloud/bin/python scripts/finalize_cloud_run.py --dry-run --reason manual_verification"
```

## Full-paper scope

- Original manifest: 2,207 logical rows = 1,544 originally runnable + 663 blocked.
- Canonicalized scope: 1,817 unique rows after removing 390 scientific duplicates; 1,154 are executable tasks.
- The apparent 490-row gap from 1,544 runnable rows to the 1,054 GraphCR campaign is exact: 390 duplicates + 8 pre-existing Kaggle-completed configurations + 13 E01 validations + 78 Louvain baseline configurations + 1 E06 postprocessing task.
- The 663 blockers remain: 468 unpublished feature definitions, 39 CLIP configurations lacking a published GraphCR-compatible adapter/equivalence validation, and 156 MSCD configurations without an author-released implementation.
- Machine-readable coverage is in `results/audits/full_scope_audit.json` and `row_level_scope_audit.csv`; the human report is `reports/FULL_REPRODUCTION_COVERAGE.md`.

Launch verification snapshot:

- 12 active experiment workers: nine service-owned and three pre-existing C0 benchmark workers incorporated by ID.
- 103 completed canonical experiments (94 preserved local plus nine completed cloud benchmark shards).
- 939 queued, zero failed.
- CPU: 100%; load average 10.84.
- RAM: 21 GiB used, about 41 GiB available of 62 GiB; swap disabled and unused.

The scheduler recognizes externally started benchmark workers, excludes their canonical IDs from its queue, and fills their slots immediately when they exit. Successful benchmark shards are canonical outputs in `results/cloud/shards`.

## Runtime and cost estimate

The refreshed non-blocking snapshot estimates 6.70 hours remaining, approximately 2026-12-07 20:18 IST, and $4.57 compute before credits, disk, tax, or currency conversion. This comprises 6.61 hours for the remaining GraphCR queue plus 0.086 hours for the 78 Louvain baselines and final postprocessing. It uses configuration-specific labeling budgets and measured per-dataset cloud/local runtime ratios, then schedules estimated worker-hours across 12 dynamic workers. It does not apply worst-case C0 timing to other datasets.

On-demand list-price basis for `us-central1` E2 custom compute:

- 12 vCPUs × $0.03319155/vCPU-hour.
- 64 GiB × $0.004446/GiB-hour.
- Total: about $0.6828426/hour.
- Authorized 24-hour compute ceiling: about $16.39 before credits, disk and tax.

The Google Cloud CLI confirms billing is enabled but does not reliably expose the remaining trial-credit balance. Machine-readable estimate: `results/benchmarks/cloud_remaining_runtime_estimate.json`.

## Numerical validation

Five identical, full-dataset configurations were rerun on Linux. Configuration hashes and input checksums match for WDC, Dexter C0, Dexter C50, Dexter C100 and MusicBrainz. Cross-platform metrics were not forced to agree:

- Dexter C0 F1 delta (cloud minus local): `+0.00550432`.
- Dexter C50: `+0.00058738`.
- Dexter C100: `+0.00342563`.
- MusicBrainz: `+0.04600631` (material and explicitly unresolved as a platform-sensitive result).
- WDC: `+0.00240416`.

The public pipeline seeds NumPy and Python RNGs, but graph/set ordering and estimators without explicit per-model states make process hash ordering relevant. Two WDC reruns with `PYTHONHASHSEED=0` were metric-identical. The cloud campaign therefore fixes the hash seed while preserving the implementation and paper configurations. See `results/benchmarks/cloud_numerical_validation.json` and `cloud_determinism_check.json`.

## Monitoring and control

Set this once in local PowerShell:

```powershell
$g = 'C:\Users\sahil\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd'
```

Status and progress:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl --no-pager --full status graphcr-cloud.service; jq '{status,completed:(.completed|length),queued,active_owned:(.running|length),active_external:(.external_running|length),failed:(.failed|length),available_memory_gb}' /home/sahil/GraphCR-Reproduction/results/cloud/progress.json"
```

Live resource snapshot:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="top -bn1 | head -5; free -h; ps -eo args | grep '[r]un_local_experiment.py' | wc -l"
```

Graceful pause (finish active experiments, checkpoint, stop admitting work):

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="cd /home/sahil/GraphCR-Reproduction && .venv-cloud/bin/python scripts/pause_local_campaign.py --progress-dir results/cloud"
```

Resume after the service has drained/exited:

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl start graphcr-cloud.service"
```

Emergency service stop (active processes may lose only their current, not-yet-atomic experiment):

```powershell
& $g compute ssh graphcr-worker --zone=us-central1-a --command="sudo systemctl stop graphcr-cloud.service"
```

Synchronize results and essential metadata to Windows:

```powershell
& $g compute scp --recurse graphcr-worker:/home/sahil/GraphCR-Reproduction/results/cloud 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction\results\' --zone=us-central1-a
& $g compute scp --recurse graphcr-worker:/home/sahil/GraphCR-Reproduction/logs/cloud 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction\logs\' --zone=us-central1-a
```

Do not start the Windows scheduler while cloud ownership is active. Stop the VM only after campaign completion, validation and synchronization:

```powershell
& $g compute instances stop graphcr-worker --zone=us-central1-a
& $g compute instances describe graphcr-worker --zone=us-central1-a --format='value(status)'
```

## Paths and recovery

- Progress: `results/cloud/progress.json`.
- Canonical atomic shards: `results/cloud/shards/`.
- Legacy artifacts: `results/cloud/legacy/`.
- Scheduler stdout/stderr: `logs/cloud/scheduler.out.log`, `logs/cloud/scheduler.err.log`.
- Per-experiment logs: `logs/cloud/experiments/`.
- Service unit source: `environment/graphcr-cloud.service`.
- Pinned dependency lock: `environment/cloud-requirements.lock.txt`.
- Environment verification: `environment/cloud_original_environment.json`.
- Pre-migration audit: `results/audits/pre_cloud_migration_audit.json`.

Atomic completed shards are rediscovered on every resume. Bounded retry is one retry per genuine worker failure; permanent failures remain visible in the machine-readable progress file.
