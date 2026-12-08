param([switch]$RetryFailed)

$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Repo '.venv-local\Scripts\python.exe'
$Runner = Join-Path $PSScriptRoot 'run_confirmation.py'
$Run = Join-Path $PSScriptRoot 'confirmation_runs'

& $Python $Runner --prepare
if ($LASTEXITCODE -ne 0) { throw 'Confirmation freeze or input verification failed.' }

$Mode = if ($RetryFailed) { '--retry-failed' } else { '--schedule' }
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$Start = @{
    FilePath = $Python
    WorkingDirectory = $Repo
    WindowStyle = 'Hidden'
    ArgumentList = @('-u', ('"' + $Runner + '"'), $Mode)
    RedirectStandardOutput = Join-Path $Run "scheduler-$Stamp.out.log"
    RedirectStandardError = Join-Path $Run "scheduler-$Stamp.err.log"
    PassThru = $true
}
$Launch = Start-Process @Start
[pscustomobject]@{
    scheduler_launcher_pid = $Launch.Id
    stdout = "scheduler-$Stamp.out.log"
    stderr = "scheduler-$Stamp.err.log"
    progress = 'progress.json'
    started = (Get-Date).ToString('o')
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Run "launch-$Stamp.json") -Encoding UTF8
$Launch
