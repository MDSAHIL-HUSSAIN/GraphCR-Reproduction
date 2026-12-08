$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ToolsPython = Join-Path $ProjectRoot '.venv-tools\Scripts\python.exe'
$UvExecutable = Join-Path $ProjectRoot '.venv-tools\Scripts\uv.exe'
$LocalEnvironment = Join-Path $ProjectRoot '.venv-local'

if (-not (Test-Path -LiteralPath $UvExecutable)) {
    & $ToolsPython -m pip install 'uv==0.9.18'
}
& $UvExecutable python install 3.10.11
if (-not (Test-Path -LiteralPath $LocalEnvironment)) {
    & $UvExecutable venv --python 3.10.11 $LocalEnvironment
}
& $UvExecutable pip install --python (Join-Path $LocalEnvironment 'Scripts\python.exe') -r (Join-Path $ProjectRoot 'requirements-local-original.txt')
& (Join-Path $LocalEnvironment 'Scripts\python.exe') (Join-Path $ProjectRoot 'scripts\verify_environment.py') --output (Join-Path $ProjectRoot 'environment\local_original_environment.json')
