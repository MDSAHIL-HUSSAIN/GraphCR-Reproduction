# Independent benchmark validation of frozen GraphCR V1

## Protocol and current evidence

Two corpora were selected before evaluating either GraphCR or V1 outcomes. Repository research records did not document using either corpus in V1 development, tuning or historical experiments. Geographic Settlements tests transfer to a new genuinely multi-source linking problem. Cora tests transfer to a different bibliographic deduplication corpus with one mixed citation source. The Cora result is a boundary test for the original source-aware filtering step, with a lower supervised pair budget and a much lower filtered ceiling. The two corpora therefore support different validation claims.

The table contains measured preparation and feature preflight results. No model-based performance on these corpora has been measured locally. Four fixed seeds, 31, 41, 59 and 71, yield eight GraphCR training jobs and 24 paired partitions. Each job trains the original learner once and applies frozen single-model and robust V1 to the same result.

| Dataset | Records | Sources | Gold entities | Gold entities with at least 3 records | Largest gold entity | Raw edges | Filtered edges | Largest filtered region | Distinct eligible feature rows | Unique label cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geographic Settlements | 3,054 | 4 | 819 | 742 | 4 | 6,194 | 4,539 | 35 | 4,093 | 2,000 |
| Cora | 1,879 | 1 | 182 | 96 | 238 | 13,893 | 5,417 | 51 | 484 | 484 |

GraphCR deduplicates edge feature rows before querying. The allowable unique-label cap is the lesser of 2,000 and the total available feature-row representatives. The four preflight seeds produced identical counts in the verified local environment. The paired arms share all labels, and V1 issues zero additional queries. Both graph preparations used zero labeled upstream comparisons.

## Dataset provenance

- **Geographic Settlements.** Leipzig distributes the OAEI-based archive and states Creative Commons licensing on the benchmark page without identifying the variant there. The release fixture is pinned by SHA-256 and can be downloaded directly. Reconstructed graph, normalized record attributes and reference are kept with local scientific data and restored from source. The four origins are DBpedia, Freebase, GeoNames and New York Times. Attributes are name and optional coordinates. The archive lists 820 group rows, including an unmatched singleton for record 4216 that also appears in a four-record match group. Deduplicating the redundant singleton declaration gives 819 disjoint groups with all 3,054 records and exactly the 4,391 documented matching pairs. No gold entity contributed to graph eligibility. [Leipzig data catalogue](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution)
- **Cora.** The pinned CC0 corpus from the Steorts, Kaplan and Sunil R package is a manually clustered bibliographic benchmark. It is a single collection of differently formatted citation records. The published raw XML and original pair table are pinned to commit 70e32d5d2e947407015de334a99bfaf35138d3ed. The package's original pair table is exactly consistent with the deterministic transitive closure into 182 entities, including 64 singleton entities and 64,578 positive pairs. The free-text citation key before markup is excluded, as are generated or source identifiers. No gold-derived sources were created. [Cora package manual and license](https://cleanzr.r-universe.dev/cora/doc/manual.html)

Neither selected release provides a similarity graph for this protocol. Pair-only MaDI-Bench tasks use sampled labeled pairs and incomplete cluster references for the full record population. They were excluded because treating unverified pairs as negatives would invalidate pairwise cluster metrics. [MaDI-Bench labeling protocol](https://wbsg-uni-mannheim.github.io/MaDI-Bench/)

## Frozen graph construction and ceilings

Both graphs use Unicode-normalized character-word-boundary TF-IDF, character lengths 2–4, and undirected union of the top 12 eligible neighbors at similarity at least 0.40. Candidate dot products are computed in sparse blocks of 128 records. Node keys are deterministic opaque hashes of source record IDs used for joining and stable ordering. Record IDs and gold assignments never enter the edge-score inputs. Cora uses tagged title, author, venue, date, volume and page values. Geographic Settlements uses only distinct-source candidates. Where both coordinates exist, score equals 0.85 times name cosine plus 0.15 times the exponential of negative great-circle distance divided by 50 km. When either coordinate is missing, the score uses name cosine. The resulting graph files carry only opaque record IDs, source name and numeric similarity. All records, including isolates, are scored. The reference stays in a separate file and is opened after graph construction. Training reads returned labels through the capped oracle.

For a partition into permitted repair regions, the maximum feasible recall is the ratio of within-region gold pairs to all true pairs. Assigning each record to the intersection of its region and gold entity attains this upper bound with precision one. Its corresponding micro-F1 ceiling is $2R/(1+R)$. These are post-construction diagnostics, obtained without training, and do not select thresholds.

| Dataset | Raw component recall ceiling | Filtered region recall ceiling | Filtered region F1 ceiling |
|---|---:|---:|---:|
| Geographic Settlements | 98.725% (4,335 / 4,391) | 98.725% | 99.358% |
| Cora | 88.182% (56,946 / 64,578) | 11.069% (7,148 / 64,578) | 19.931% |

The low filtered ceiling on Cora makes it a stringent test of the pipeline boundary. It limits any conclusion about generalization beyond the preserved GraphCR input scope. Graph or architecture changes based on this observation belong in a separate follow-up.

## Reproduce

Use the existing research Python environment. From the repository root:

```powershell
$py = '.\.venv-local\Scripts\python.exe'
$env:PYTHONHASHSEED = '0'
& $py research/v1_validation/benchmark/prepare.py --dataset all
& $py research/v1_validation/benchmark/run.py --dataset settlements --seed 31 --preflight
& $py -m unittest discover -s research/v1_validation/benchmark -p 'test_*.py' -v
```

Four unit tests and all eight corpus-and-seed preflights passed locally. The prepared graph and truth artifacts total less than 6 MB including the raw downloads. For cloud execution, transfer the two prepared corpus folders under `data/independent_validation` or recreate them from the pinned downloads. The worker compares the result of either process to [the dataset freeze](../v1_validation/benchmark/input_freeze.json). The two corpus folders must contain `graph/{vertices,edges}.json`, `reference.json` and `preparation.json`. Run one process per corpus and seed. Set `PYTHONHASHSEED=0` and use a matching scientific environment. Record the pushed commit with each result:

```bash
PYTHONHASHSEED=0 "$PY" research/v1_validation/benchmark/run.py \
  --dataset settlements --seed 31 --out "$RUNS/settlements_31"
"$PY" research/v1_validation/benchmark/summarize.py --results "$RUNS" --out "$RUNS/summary"
```

Durable checkpoints save the trained classifier, input features, predictions, region inputs, oracle calls and original partition separately from the two refinement arms. Scores are recomputed from saved memberships by independent pair enumeration. Per-job results preserve pair errors by cluster size, precision, recall, F1, unique labels, wall time, peak resident memory and output hashes. Aggregation reports each corpus individually with paired, seed-level gains. Four seeds of a corpus remain dependent observations. A conventional signed-objective comparison, if the matched A3 diagnostic is compatible with these checkpoints, would test its ranking on exactly the same candidate banks without retraining.
# Independent benchmark results

Independently audited jobs completed: 8 of 8.

| Dataset | Arm | Seeds | Mean F1 (%) | Mean paired gain (pp) | Paired gain SD (pp) | W/T/L |
|---|---|---:|---:|---:|---:|---|
| settlements | graphcr | 4 | 99.098301 | +0.000000 | 0.000000 | 0/4/0 |
| settlements | single_model | 4 | 99.329629 | +0.231328 | 0.208453 | 4/0/0 |
| settlements | robust | 4 | 99.329629 | +0.231328 | 0.208453 | 4/0/0 |
| cora | graphcr | 4 | 19.908007 | +0.000000 | 0.000000 | 0/4/0 |
| cora | single_model | 4 | 19.931406 | +0.023399 | 0.009460 | 4/0/0 |
| cora | robust | 4 | 19.931406 | +0.023399 | 0.009460 | 4/0/0 |

Seed repetitions share a corpus and graph. Interpret results within each corpus.

Missing jobs: none.
Invalid audit jobs: none.

## Scientific interpretation

All eight graph/seed jobs and 24 saved partitions passed the final disk audit. Each Settlements job used 2,000 downstream labels. Each Cora job used all 484 eligible labels. Both refinement arms made zero additional queries. Robust and single-model V1 had identical metrics for every job.

Settlements improved in all four seeds, by 0.2313 percentage points on average, with mean precision rising from 99.6723% to 99.9654% and mean recall from 98.5311% to 98.7019%. Cora gained 0.0234 points and stayed near its 11.069% filtered-component recall ceiling. Settlements supports transfer to one independent four-source corpus. Cora is a single-source stress test of the shared graph boundary.

The cloud finalizer produced the audit and reports before an unset HOME environment variable prevented GitHub publication and its normal shutdown. The audit was subsequently retrieved and synchronized locally. No benchmark runs were repeated for publication.
