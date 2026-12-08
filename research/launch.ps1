param([switch] $RetryFailed)

$ErrorActionPreference = 'Stop'
$researchDir = $PSScriptRoot
$projectDir = Split-Path -Parent $researchDir
$exe = Join-Path $projectDir '.venv-local\Scripts\python.exe'
$manifestPath = Join-Path $researchDir 'checkpoints\manifest.json'
$progressPath = Join-Path $researchDir 'checkpoints\progress.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$resultDir = Join-Path $researchDir 'results\raw'
$observed = @{}
$byteCounts = @{}
foreach ($job in $manifest.jobs) {
    $inputDir = Join-Path $projectDir $job.input_graph
    $byteCounts[$job.id] = [double]((Get-ChildItem -LiteralPath $inputDir -Recurse -File |
        Where-Object { $_.FullName.Substring($inputDir.Length) -match 'edges' } |
        Measure-Object Length -Sum).Sum)
    $shardPath = Join-Path $resultDir ($job.id + '.json')
    if (Test-Path -LiteralPath $shardPath) {
        $result = Get-Content -LiteralPath $shardPath -Raw | ConvertFrom-Json
        if ($result.status -eq 'completed' -and $result.config_hash -eq $job.config_hash) {
            $observed[$job.id] = $result.runtime_seconds
        }
    }
}
$small = 'wdc_-1_31'
$large = 'dexter_c0_0.3_31'
$estimates = @{}
if ($observed.ContainsKey($small) -and $observed.ContainsKey($large)) {
    $scale = ($observed[$large] - $observed[$small]) / ($byteCounts[$large] - $byteCounts[$small])
    $fixed = $observed[$small] - $scale * $byteCounts[$small]
    foreach ($job in $manifest.jobs) {
        $seconds = if ($observed.ContainsKey($job.id)) { $observed[$job.id] }
            else { [math]::Max(1, $fixed + $scale * $byteCounts[$job.id]) }
        $estimates[$job.id] = [math]::Round($seconds, 1)
    }
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$stdoutPath = Join-Path $researchDir "logs\coordinator-$stamp.out.log"
$stderrPath = Join-Path $researchDir "logs\coordinator-$stamp.err.log"
$arguments = @('-u', 'research/run_experiments.py')
if ($RetryFailed) { $arguments += '--retry-failed' }
$launchedEpoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
$process = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $projectDir `
    -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
$progress = $null
for ($attempt = 0; $attempt -lt 80; $attempt++) {
    if (Test-Path -LiteralPath $progressPath) {
        $candidate = Get-Content -LiteralPath $progressPath -Raw | ConvertFrom-Json
        if ($candidate.updated_epoch -ge $launchedEpoch -and
            ($candidate.active -or $candidate.status -ne 'running')) {
            $progress = $candidate
            break
        }
    }
    if ($process.HasExited) { break }
    Start-Sleep -Milliseconds 250
}
if (-not $progress) {
    throw "Could not verify coordinator startup. Inspect $stderrPath and $progressPath."
}
$datasetEstimates = @{}
foreach ($group in ($manifest.jobs | Group-Object dataset)) {
    if ($estimates.Count -gt 0) {
        $datasetEstimates[$group.Name] = [math]::Round(
            ($group.Group | ForEach-Object { $estimates[$_.id] } | Measure-Object -Sum).Sum, 1)
    }
}
$total = if ($estimates.Count) { ($estimates.Values | Measure-Object -Sum).Sum } else { $null }
$remaining = if ($estimates.Count) {
    ($manifest.jobs | Where-Object { -not $observed.ContainsKey($_.id) } |
        ForEach-Object { $estimates[$_.id] } | Measure-Object -Sum).Sum
} else { $null }
$status = @{
    method = 'Impact GraphCR'
    version = $manifest.jobs[0].config.version
    implementation_hash = $manifest.jobs[0].implementation_hash
    initial_status = $progress.status
    coordinator_pid = $progress.pid
    process_launcher_pid = $process.Id
    first_active_worker = $progress.active
    command = "$exe $($arguments -join ' ')"
    working_directory = $projectDir
    manifest = $manifestPath
    progress_file = $progressPath
    checkpoints = $resultDir
    log_directory = (Join-Path $researchDir 'logs')
    coordinator_stdout = $stdoutPath
    coordinator_stderr = $stderrPath
    benchmark_seconds = $observed
    per_job_estimated_seconds = $estimates
    per_dataset_estimated_seconds = $datasetEstimates
    measured_anchor_estimate_initial_seconds = $total
    measured_anchor_estimate_remaining_at_launch_seconds = $remaining
    estimated_three_seed_seconds = if ($null -ne $total) { 3 * $total } else { $null }
    launch_epoch = $launchedEpoch
    limitations = @(
        'Two-point estimate based on measured WDC and Dexter C0 runtimes and on-disk edge bytes.',
        'Estimates exclude coordinator startup, other workloads and memory admission waits.',
        'Missing pairs are query-eligible, so comparison to published GraphCR is preliminary.',
        'Oracle usage is capped at 2000 unique answers. Some configurations may use fewer.',
        'Pair recovery is confined to each original component. Evaluation counts all gold pairs.'
    )
}
$statePath = Join-Path $researchDir 'research_state.json'
$stateTemp = "$statePath.$PID.tmp"
$status | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $stateTemp -Encoding utf8
Move-Item -LiteralPath $stateTemp -Destination $statePath -Force
$status | ConvertTo-Json -Depth 12
