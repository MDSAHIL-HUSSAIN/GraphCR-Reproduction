# Impact GraphCR handoff

The initial campaign contains 13 complete graphs, seed 31, zero injected noise, with a cap of 2,000 perfect-oracle answers per graph. The Windows scheduler executes one experiment at a time with one inner thread in the existing `.venv-local` environment. All input hashes come from the baseline manifest and are verified before loading. WDC and Dexter C0 at 0.30 are measured preflights from this same manifest. They count toward the 13 jobs and do not run again on resume.

From the GraphCR-Reproduction directory, these commands show the current progress and active worker stage.

```powershell
Get-Content research/research_state.json
$p = Get-Content research/checkpoints/progress.json -Raw | ConvertFrom-Json
$p
if ($p.active) { Get-Content -LiteralPath $p.active.log -Tail 20 }
```

The launch snapshot records the PID, exact command, logs, manifest, code identity, checkpoints, measured runtimes and rough estimates. For current status use `research/checkpoints/progress.json`. The active job shard in `research/results/raw/` also records its stage and timestamp.

If the coordinator exits before finishing, confirm its recorded PID and worker PID have exited. Resume using the same launch command. Existing completed shards and matching artifacts are reused. Add `-RetryFailed` only after diagnosing the failure. A matching checkpoint is required to reuse a completed job.

```powershell
& .\research\launch.ps1
```

Treat the published F1 values as approximations. Use the verified reproduction later and preserve the documented MusicBrainz cross-platform discrepancy. The initial comparison measures the complete system. Querying unobserved pairs changes the eligible oracle population, so isolate the cut correction on a common query frame in contribution-specific validation if warranted. Funding, paid APIs, GPU access, or Google Cloud operations are unnecessary for this run.

The initial pass evaluates precision, recall, F1, changed TP/FP/FN, oracle use and wall time. Inspect the decision logs and failure cases before freezing any confirmation round. The confirmation configuration is a draft. A meaningful improvement should survive the published reference's digitization tolerance where comparable and later be supported against paired reproduced results across seeds. Retain every graph and all negative or null outcomes.
