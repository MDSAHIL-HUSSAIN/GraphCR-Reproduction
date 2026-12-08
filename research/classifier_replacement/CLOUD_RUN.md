# Fixed-ledger classifier replacement

This campaign replaces only the final classifier. It uses the RF-selected labels and the exact final fit rows from the frozen original campaign. The 2,000 unique supervised answers sometimes include discarded WDC initialization probes. WDC also uses 1,000 upstream supervised pairs and gold-conditioned eligibility.

Seed 31 is development evidence. The model configurations are frozen before any cloud result, including all three repeated seeds. There is no probability recalibration or post-hoc tuning. The calibration diagnostics cover unqueried retained edges of the same benchmarks and are not an external test. Frozen V1 and GraphCR source remain intact.

The local paths for the archived experiments are `research/active_acquisition/cloud_retrieved/` (CPAL), `research/v2/`, `research/v2_shared/` and `research/v2_verifier/` (cross-component recovery). The original artifacts are read in place.

Windows PowerShell monitoring

```powershell
$pin = 'SHA256:S68+cNIw4rXmkDosCSC/IxiZIh1668fl2t9GfZr8l0U'
$hostArgs = @('sahil@graphcr-worker','--project=graphcr-reproduction','--zone=us-central1-a','--tunnel-through-iap','--quiet','--ssh-flag=-batch','--ssh-flag=-hostkey',"--ssh-flag=$pin")
$run = '/home/sahil/GraphCR-Reproduction/research/classifier_replacement/cloud_runs'
gcloud compute instances describe graphcr-worker --project graphcr-reproduction --zone us-central1-a --format='value(status,lastStopTimestamp)'
gcloud compute ssh @hostArgs "--command=cat $run/progress.json"
gcloud compute ssh @hostArgs '--command=systemctl status graphcr-classifiers.service graphcr-classifiers-finalize.service --no-pager; systemctl list-timers --all --no-pager'
gcloud compute ssh @hostArgs '--command=sudo journalctl -u graphcr-classifiers.service -u graphcr-classifiers-finalize.service -n 35 --no-pager'
```

After shutdown the output remains on the attached disk. Use a retrieval-only boot with both classifier services and both shutdown timers blocked before retrieving the output. Keep the completed runs and their checksums.
