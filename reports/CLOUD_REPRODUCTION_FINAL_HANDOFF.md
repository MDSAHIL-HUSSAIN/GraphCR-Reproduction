# GraphCR Google Cloud reproduction handoff

The runnable reproduction is complete. All 13 graphs across the five dataset variants were covered. The expanded campaign used the perfect oracle, paper-aligned feature sets where available, and declared replacement seeds 31, 41 and 59. All audited GraphCR and Louvain experiment shards are complete.

## Manifest reconciliation

| Disposition | Original manifest rows |
| --- | ---: |
| Canonical GraphCR execution shards, 960 cloud and 94 local | 1,054 |
| Official-code Louvain runs, 39 unweighted and 39 similarity-weighted | 78 |
| E01 input validations | 13 |
| Imported Kaggle outcomes | 8 |
| E06 eligibility check, Figure 8 partial | 1 |
| Scientific duplicates covered by canonical outcomes | 390 |
| Blocked unpublished feature sets f05–f08 | 468 |
| Blocked CLIP integration | 39 |
| Blocked MSCD methods | 156 |
| Failed canonical outcomes | 0 |
| Remaining runnable jobs | 0 |
| **Total logical rows** | **2,207** |

The canonical manifest contains 1,817 rows. There are 1,145 completed execution or validation shards, eight separately imported outcomes, one completed eligibility check, and 663 blocked configurations. Public CLIP code is available in a separate framework, but equivalent GraphCR input semantics and results were unverified. No author-released MSCD implementations were identified. The complete Bayesian comparison in Figure 8 remains blocked by those unavailable baselines. The cloud row audit retains the original E06 “pending” disposition. Its final disposition is recorded in the E06 eligibility artifact and the reconciled local audit.

One Dexter C0 similarity-weighted Louvain run at threshold 0.30 and seed 59 was terminated after its unchanged-runner retry finished in 39.67 seconds with F1 88.2728%. No completed experiment was repeated. A separately archived diagnostic attempt also finished and differed from the retry by about 0.003 pp. The cause of the original stall was not established. The follow-up service resumed from completed shards, leaving the 77 prior Louvain results intact.

## Scientific validation and paper comparison

- All 13 local graph directory hashes and all 13 cloud graph directory hashes match the manifest using the original Windows filename ordering. Twelve match the native Linux ordering as well. WDC has identical bytes in all four checked files. Its mixed-case filenames change directory hash order on Linux.
- The audit checked canonical configuration hashes and shard identities, seeds, nominal oracle budgets, feature sets, graph claims and duplicate accounting. It recomputed precision, recall and F1 from TP, FP and FN for 1,140 executions and imported outcomes with metrics, plus separate checks of the 13 E01 initial-graph metric rows. Record-level cluster partitions and oracle-event ledgers were unavailable for independent replay of this original campaign.
- Against the vector-digitized Figure 7 GraphCR-2000 reference, the corresponding configurations averaged 90.2084% reproduced F1 versus 89.6124% published. The mean gap was +0.5960 pp. Excluding WDC, the mean signed gap was +0.0998 pp and the largest absolute gap was 0.8482 pp. Two of those 12 configurations fell within the ±0.10 pp digitization tolerance. This is approximate agreement across three replacement seeds.
- WDC accounted for most of the mean gap. Its local graph has 5,534 records, 7,803 gold pairs and 5,452 predicted edges. Its reconstruction used 1,000 upstream supervised labels, three-fold calibration and a gold-conditioned eligible record population. The downstream 2,000-label setting produced 97.837% F1 versus 91.287% digitized. The WDC result supports a reconstructed-input comparison.
- The archived five-configuration Linux/Windows cross-check records numerical variation despite matching configuration hashes. MusicBrainz had the largest single-run difference at about +4.60 pp. Original random seeds and WDC input equivalence remain unverified.

[GraphCR paper and Figure 7](https://doi.org/10.1145/3735511)

## Runtime, artifacts and shutdown

The main cloud scheduler ran for 14 h 48 min. Successful paper follow-up and aggregation finished 15 h 14 min after main launch. The runtime estimator excluded 91 zero-budget auxiliary observations from GraphCR timing ratios, estimated the auxiliary phase independently, and reported zero remaining jobs, runtime and incremental compute cost after follow-up. Four tests passed locally.

The cloud archive SHA-256 is `1a64ff3bdb11816b5635b36e04b9a65906e0c870f4002241f871f8b38419073c`. The archive contains both manifests, canonical and imported outcomes, plots, tables, configuration and environment records, saved logs, timing observations, WDC preparation trace and stalled-worker recovery provenance. No saved trained models were found in this original campaign. No duplicate datasets were transferred.

- [Checksum-verified cloud archive](../results/cloud_reproduction_archive/final.tar.gz)
- [Machine-readable reconciliation and validation](../results/cloud_reproduction_archive/reproduction_audit.json)
- [Aggregated CSV including Kaggle](../results/cloud_reproduction_archive/paper_results_with_imports.csv) and [JSON](../results/cloud_reproduction_archive/paper_results_with_imports.json)
- [Figure 7 comparison](../results/cloud_reproduction_archive/figure7_comparison.csv)
- [Cloud validation before shutdown](../results/cloud_reproduction_archive/final/finalizer-dry-run.json)
- [E06 eligibility](../results/cloud_reproduction_archive/final/results/comparisons/e06_status.json)
- [Systemd campaign journal](../results/cloud_reproduction_archive/final/campaign-journal.log)

Google Cloud confirmed `TERMINATED` at 2026-12-08 04:17:27 IST on the retained instance and boot disk. The guest finalizer validated the shards and requested poweroff after local archive verification. The control-plane stop completed the transition. VM uptime was 22:45:03 including setup. Estimated compute at the rate documented in the cloud handoff was **US$15.54** before credits, disk and taxes. Actual billed cost was unavailable. The archived journal ends before guest poweroff, and the controller status is saved separately. [Final VM status](../results/cloud_reproduction_archive/vm_final_status.json)

## Restart the retained VM

```powershell
$g = "$env:LOCALAPPDATA\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
& $g compute instances start graphcr-worker --project=graphcr-reproduction --zone=us-central1-a
& $g compute ssh sahil@graphcr-worker --project=graphcr-reproduction --zone=us-central1-a
```

The guest repository is `/home/sahil/GraphCR-Reproduction`. Check the persisted services and deadline timer immediately after startup. A persistent deadline timer may trigger when a VM boots after the original deadline.


