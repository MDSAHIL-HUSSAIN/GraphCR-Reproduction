# CPAL cloud campaign

The campaign runs seed 31 first, then 41, 59 and 71 with the same acquisition policy. It compares newly learned GraphCR and robust V1 partitions with the validated frozen baselines. The acquisition checkpoint saves the new Random Forest, query trace, oracle ledger, incumbent partition, and region inputs. The final checkpoint saves the refined partition and independent metrics.

Results stay on the retained VM disk. A completed acquisition checkpoint is reusable after interruption. An interruption before that checkpoint restarts acquisition with the same deterministic configuration.

```powershell
$vm = 'sahil@graphcr-worker'
$cloud = @('--project=graphcr-reproduction','--zone=us-central1-a','--tunnel-through-iap','--quiet')
gcloud compute ssh $vm @cloud --command='cat /home/sahil/GraphCR-Reproduction/research/active_acquisition/cloud_runs/progress.json'
gcloud compute ssh $vm @cloud --command='systemctl status graphcr-cpal.service --no-pager; systemctl list-timers "graphcr-cpal*" --all --no-pager; sudo journalctl -u graphcr-cpal.service -n 40 --no-pager'
gcloud compute ssh $vm @cloud --command='tail -n 20 /home/sahil/GraphCR-Reproduction/research/active_acquisition/cloud_runs/*/worker.log'
gcloud compute instances describe graphcr-worker --project graphcr-reproduction --zone us-central1-a --format='value(status,lastStopTimestamp)'
gcloud compute scp 'sahil@graphcr-worker:/home/sahil/GraphCR-Reproduction/research/active_acquisition/cloud_runs/scientific_report.json' . @cloud
```

The progress file gives job counts by seed, worker PIDs, CPU and memory, partial F1, ETA, and projected remaining compute cost. The first ETA uses local counterfactual timings and historical learning runtimes. It updates as comparable jobs finish.

The guest result directory is `/home/sahil/GraphCR-Reproduction/research/active_acquisition/cloud_runs`. The finalizer writes `scientific_report.json`, `final_audit.log`, and `shutdown.json` before poweroff. The WDC results retain the reconstructed input graph and upstream supervision caveat.

## Verified launch

The guest reported `graphcr-cpal.service` active with PID 2056. The first progress snapshot showed seed 31 running, 11 active workers out of a maximum of 12, 41 jobs queued, zero reported failures, and 92.5% CPU utilization. The initial projected remaining run was 3,010 seconds and $0.57 in VM compute. This estimate used local counterfactual benchmarks and historical runtimes. Live runs replace historical estimates as they complete.

The primary finalizer deadline is 2026-12-09 13:49:30 IST. The independent VM poweroff failsafe is 13:52:30 IST. The $16.39 ceiling reuses the previously authorized 24-hour compute envelope from the first CPAL boot attempt. The old reproduction's autostart and shutdown chain is guarded from triggering during CPAL. For WDC the campaign uses a separately staged frozen graph, verified with the original case-insensitive Windows filename ordering on Linux.

## Dexter shard-order recovery

The first Linux attempts exited at the warm-start validation guard. Nine Dexter jobs eventually failed, spanning all thresholds of C0, C50, and C100. GraphCR's CSV reader used the operating system's enumeration of the numbered vertex and edge shards. The Linux order differed from the order used by the frozen Windows runs, so identical graph bytes and seeds yielded different acquisition inputs. The worker now replays the frozen shard order and verifies file membership and the ordered warm-start ledger before the first CPAL batch. The selector, Random Forest, and V1 refinement keep their frozen configuration.

The two previously completed MusicBrainz results were validated and reused when systemd resumed the campaign. The original failure snapshot and attempt counts are archived on the guest under `cloud_runs/recovery_20261208T084542Z`. Each job appends a timestamped attempt banner to its existing worker log. The resumed scheduler estimates remaining time using completed job runtimes and the seed-31 phase boundary. The original $16.39 ceiling and December 9 deadline remain in the systemd command and timer.
