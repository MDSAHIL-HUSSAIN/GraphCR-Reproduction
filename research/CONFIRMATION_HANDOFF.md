# Frozen GraphCR confirmation

The local scheduler runs all 13 graph configurations at seeds 41, 59 and 71. Seed 31 remains separate. The manifest pins the audited scientific sources, vendored GraphCR tree, configuration, graph checksums, environment, WDC provenance and instrumentation. Only the three predetermined seed values differ from the development configuration. The primary comparison is robust refinement against the paired GraphCR incumbent. The single-model comparison is secondary.

Each job fits one GraphCR incumbent and checkpoints it before either refinement arm. The local and synchronized Google Cloud reproduction shards contain aggregate baseline results. They lack the compatible fitted model, ordered predictions and oracle ledger required for paired reuse. The local scheduler is separate from the Google Cloud campaign.

## Monitor from PowerShell

```powershell
Set-Location 'D:\E Drive\Project\ERmodel\GraphCR-Reproduction'
$run = 'research\confirmation_runs'
$p = Get-Content -LiteralPath "$run\progress.json" -Raw | ConvertFrom-Json
[pscustomobject]@{
    Status = $p.status
    SchedulerPID = $p.scheduler_pid
    Total = $p.total_experiments
    Completed = @($p.completed).Count
    Running = $p.active_worker_count
    Queued = @($p.queued).Count
    Failed = @($p.failed.PSObject.Properties).Count
    MaximumWorkers = $p.max_workers
    CpuPercent = $p.cpu_percent
    AvailableRamGiB = [math]::Round($p.available_physical_ram_gib, 2)
    RamReserveGiB = $p.reserve_gib
    EtaSeconds = $p.estimated_remaining_wall_seconds
}
$p.running | Format-Table id,pid,stage,rss_gib,peak_rss_gib,cpu_percent_one_logical_cpu
$p.dataset_times | ConvertTo-Json -Depth 4
$p.failed | ConvertTo-Json -Depth 4
Get-Process -Id $p.scheduler_pid -ErrorAction SilentlyContinue
```

Read the latest scheduler messages or inspect a worker log.

```powershell
Get-ChildItem "$run\scheduler-*.log" | Sort-Object LastWriteTime -Descending |
    Select-Object -First 2 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 30 }
Get-ChildItem "$run\logs" | Sort-Object LastWriteTime -Descending | Select-Object -First 8
Get-Content -LiteralPath "$run\logs\wdc_-1_41.log" -Tail 30
Get-FileHash -LiteralPath "$run\manifest.json" -Algorithm SHA256
```

Resume after verifying that the scheduler process has exited. The scheduler validates completed bundles and adopts surviving workers. An explicit retry is available for failed jobs after inspecting their logs. Confirmed fits and arms are reused. An artifact with invalid checksums requires investigation.

```powershell
& .\research\start_confirmation.ps1
# After diagnosing failures, explicitly requeue failed jobs
& .\research\start_confirmation.ps1 -RetryFailed
```

The scheduler samples CPU and physical RAM once a second. It reserves 1.75 GiB of available physical memory, uses prior dataset-specific worker peaks plus a margin to forecast future demand, and refreshes forecasts with measured process-tree high-water marks. It prioritizes Dexter C0 whenever a C0 fits, fills capacity with lighter jobs and can admit up to 12 workers. Each worker uses one compute thread. System CPU is reported across all 20 logical processors on this machine. A blank ETA means the current memory envelope cannot accommodate every remaining dataset class. Memory and ETA change as the machine's workload changes.

## Checkpoints and reports

| Location | Contents |
| --- | --- |
| `manifest.json` | Frozen provenance, per-job configuration and learning-cache hashes |
| `launch-*.json`, `progress.json`, `worker_state/`, `logs/` | Scheduler and worker PIDs, live telemetry, per-stage status and logs |
| `checkpoints/<learning_cache_key>/` | Compressed classifier and region inputs, original and filtered graph order and features, final ordered training examples, raw hard predictions, probabilistic predictions and complete oracle call ledger |
| `arm_checkpoints/<job_id>/` | Atomically saved refinement arms for resume |
| `results/<job_id>/` | Independently recomputed metrics and audit, final refined partitions, complete candidate banks, model weights, truth-draw indices and all scored moves with the accepted choice |
| `confirmation_analysis.md`, `.csv`, `.json` | Automatically generated after 39 valid jobs. An incomplete run produces `partial_analysis.*` when results are available. |

The gold labels used for final evaluation remain in the original input files. Simulated truth indices refer to the candidate list in each bank and are hypothesis draws. Each worker validates the final clusters by explicit pair enumeration against an independent benchmark reader. It also checks the full 2,000 unique downstream labels, both arms' shared candidate and truth draws, and the WDC upstream trace. WDC is a fixed-input comparison with 1,000 upstream training labels and gold-conditioned record eligibility. Downstream bootstrap retries can increase logical calls through cached answers while preserving the unique-label cap.

The compressed joblib files are local trusted inputs. The JSONL streams list ordered components and edges. Read refinement event records sequentially to recover which current partition and candidate produced each score, including rejected candidates and reversals. Result checksums cover every artifact in each result bundle and link back to the common fitted checkpoint.
