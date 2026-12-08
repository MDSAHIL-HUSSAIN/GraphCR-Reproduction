# GraphCR frozen V1 validation handoff

The prior ablation results are published and are outside both remaining campaigns. Source revisions are fixed by the launch commit. The frozen V1 tag retains the original code and archive hashes.

## Cached sensitivity

Run from the workspace root with the GraphCR environment.

```powershell
$commit = (git rev-parse HEAD).Trim()
& ./.venv-local/Scripts/python.exe -m research.v1_validation.local_sensitivity research/v1_validation/results/sensitivity $commit
```

The runner admits four workers on the local machine, resumes exact receipt-compatible variants and audits every partition. Its progress and raw material are under `research/v1_validation/results/sensitivity`. Compact results synchronize to `results/v1-sensitivity`. It evaluates both levels of exact-search limit and model strength on all 39 recoverable frozen inputs without rebuilding seed 31.

## Independent benchmarks

The cloud installer launches eight graph-and-seed comparisons on the existing VM. Settlements is the primary independent four-source multi-record corpus with 2,000 oracle labels. Cora is a separately reported single-source stress case with 484 structurally eligible labels and an 11.069% filtered recall ceiling. The frozen manifest stores both prepared graph identities and the benchmark protocol governs source checks.

```powershell
pwsh -File research/v1_validation/launch_benchmarks.ps1
```

The launch script requires the already verified remaining authorization of USD 16.39 by December 9, 2026 at 13:52:30 IST. It sets a stricter one-hour VM cap at an estimated USD 0.683025, before storage and networking, and an installation watchdog. The systemd scheduler runs each seed concurrently as memory permits. A separate finalizer independently audits all complete partitions, saves raw artifacts on the retained disk, publishes reports to `results/v1-independent-benchmarks` and powers the instance off.

While the VM is running, read `/home/sahil/GraphCR-V1-Validation-results/progress.json` over SSH. Once stopped, consult the results branch. If publishing fails, use the retained disk. With a separately authorized retrieval boot, use this copy command and stop the VM afterward:

```powershell
$g = Join-Path $env:LOCALAPPDATA 'Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd'
& $g compute scp --recurse sahil@graphcr-worker:/home/sahil/GraphCR-V1-Validation-results research/v1_validation/results/ --project=graphcr-reproduction --zone=us-central1-a
```

## Benchmark completion and recovery

The cloud audit passed all eight jobs. The cloud finalizer had already written the reports when an unset HOME variable blocked its publish and shutdown calls. The disk reports were recovered without rerunning experiments and published on main. The retrieval boot installed a service guard and a short shutdown timer. Any future authorized benchmark launch must explicitly remove the retrieval guard before admitting work.
