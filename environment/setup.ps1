$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root '.venv'
if (-not (Test-Path -LiteralPath $Venv)) {
    py -3.11 -m venv $Venv
}
& (Join-Path $Venv 'Scripts\python.exe') -m pip install --upgrade pip
& (Join-Path $Venv 'Scripts\python.exe') -m pip install -r (Join-Path $Root 'requirements.txt')
& (Join-Path $Venv 'Scripts\python.exe') (Join-Path $Root 'scripts\verify_environment.py')
