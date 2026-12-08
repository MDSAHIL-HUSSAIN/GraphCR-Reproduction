$env:PYTHONPATH = 'research'
Wait-Process -Id 115092 -ErrorAction SilentlyContinue
& .\.venv-local\Scripts\python.exe -u research/refinement_runs/validate_saved_results.py
exit $LASTEXITCODE
