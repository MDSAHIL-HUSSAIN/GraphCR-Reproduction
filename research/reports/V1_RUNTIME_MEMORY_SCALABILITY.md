# Frozen V1 runtime, memory and observed scalability

## Historical matched observations

The 39 frozen runs used the same inputs, oracle ledger and upstream model for the paired arms. They ran on Windows under a memory-aware parallel scheduler. The stage totals sum elapsed times inside workers. They are distinct from the 10,386.52 seconds of campaign wall time measured through the start of analysis. Upstream stage timing subtracts measured capture I/O. CPU spent instrumenting the code and parallel contention are still present.

| Shared stage | Summed elapsed (s) |
|---|---:|
| Input | 220.50 |
| Filtering and features | 2,761.84 |
| Active learning | 14,233.46 |
| Classifier fit and search | 2,873.94 |
| GraphCR resolution and predictions | 323.85 |
| Shared stage total | 20,413.59 |
| Single-model V1, capture writes excluded | 564.87 |
| Robust V1, capture writes excluded | 569.04 |
| Single-model V1, capture writes included | 573.40 |
| Robust V1, capture writes included | 577.57 |

Robust V1 adds 2.79% relative to the recorded common path. The single-model arm adds 2.77%. Each arm evaluated 143,230 alternatives across its actual sweeps. The robust arm accepted 2,962 replacements, compared with 3,194 in the single-model arm. The single criterion takes one model's mean but still constructs and scores the other models; it saves little compute in the existing implementation. Independent audit and other artifact-writing effects are not separable from the residual campaign timers.

Seed 31 is an earlier development campaign. It recorded 52.27 seconds of robust refinement over 13 configurations, a 1.33% increment over its recorded common path. Those totals use different instrumentation and concurrency and should be reported separately.

## Region sizes and memory

| Variant | Verified jobs | Maximum records in graph | Maximum region with a bank | Median robust time (s) | Highest sampled process-tree RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| dexter_c0 | 9 | 21,023 | 362 | 68.30 | 1.77 |
| dexter_c100 | 9 | 8,123 | 81 | 1.38 | 0.44 |
| dexter_c50 | 9 | 9,608 | 90 | 2.26 | 0.61 |
| musicbrainz | 9 | 19,375 | 1,160 | 1.66 | 0.21 |
| wdc | 3 | 5,534 | 15 | 0.41 | 0.16 |

The largest region with a recorded bank contained 1,160 records in `musicbrainz_0.35_41`. Historical RSS is a sampled high-water mark for the whole worker process tree, including GraphCR. It is neither an exact hardware maximum nor a V1-only footprint. Graph size, candidate count and region size are covariates. Thresholds and seeds share underlying records, so these plots describe observed scaling within this workload.

V1 required zero additional oracle labels. GraphCR used 2,000 unique downstream labels per job. The reconstructed WDC input separately used 1,000 upstream labels and gold-conditioned eligibility.

[Per-job data](../v1_validation/efficiency_artifacts/historical_runtime.csv) Â· [Figures](../v1_validation/efficiency_artifacts/v1_efficiency.pdf) Â· [Complexity bounds](V1_COMPUTATIONAL_COMPLEXITY.md)


## Controlled downstream timing pilot

On the same local machine, one worker with one numerical library thread ran three isolated warm replays of MusicBrainz 0.40 seed 41, alternating the arm order. Every result reproduced its archived partition exactly. With regional inputs already loaded, median wall time was 1.251 seconds for single-model V1 and 1.256 seconds for robust V1. The process peak across the whole pilot was 129.4 MiB, including loading and all replays. Incumbent materialization took 0.007 seconds at the median and represents serialization-ready grouping of cached regional memberships.

The pilot does not measure cold GraphCR filtering, feature generation, learning, or resolution. Those stages are represented by the historical timers above. A new controlled cold pipeline comparison would require GraphCR learning to be rerun, which would consume resources and introduce an execution setting distinct from the exact archived comparison.

[Timing pilot record](../v1_validation/efficiency_artifacts/timing_pilot_musicbrainz_0.4_41.json)
