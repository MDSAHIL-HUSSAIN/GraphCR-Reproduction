# Expanded candidate validation for budget-matched post-V1 verification

**Decision. Keep frozen V1 as the benchmark-wide pipeline.** The expanded banks expose substantial additional headroom, but the new ranking spends too much of the 200-answer budget rejecting joins. At 200 labels, the two expanded banks added about 0.21–0.23 percentage points over reranked discarded edges in a conditional replay. Those gains exclude the cost of giving up 200 training labels. Two end-to-end pilots are available, and the expanded banks reduced the gain from discarded edges on WDC. There is insufficient evidence for the 52-run campaign.

## Evidence and controls

The study covers the original 13 full graph configurations and all five variants at development seed 31. Counts summed across thresholds are pair observations, so repeated pairs can appear in multiple configurations. F1 averages weight each graph configuration equally.

- **Bank A** includes all original raw record edges connecting different filtered components. The legacy policy reduces them to the strongest edge per V1 fragment join. All 13 legacy fragment-join counts, direct implied true-pair masses and candidate-connected ceilings reproduced the preceding GraphCR audit.
- **Bank B** adds the archived V2 top-16 sparse text and identifier candidate identities. The reuse check verified archive bytes, frozen partitions, record order, raw and filtered component IDs, and the candidate-generation source hash. The archive's training data, verifier scores, proposal eligibility and merge histories were excluded from ranking and acceptance. Bank B inherits the archived WDC field-extraction limitation.
- **Bank C** adds fragment-level search to Bank A. Record fields are projected through one allowlist schema per source format, with case and punctuation normalization. Sparse character 3–4-gram TF-IDF vectors are summed and L2 normalized per fragment. Each fragment retrieves up to 16 other profiles across filtered components. Its three records closest to its centroid supply representative pairs for a retrieved join. Exact normalized identifier blocks of up to 64 records add another channel. The same procedure and settings apply to all five variants. Structured fields contribute typed text evidence, with no hard compatibility rule or unit conversion. Music metadata uses title, artist, album, track number and duration. Dexter and WDC use native catalogue fields. Opaque record IDs support indexing only.

Record-pair masks preserve text, identifier, raw-edge and fragment-profile provenance. The generator excludes gold IDs, labels and derived benchmark keys by allowlisting source attributes. Retrieval extends the scope of the original graph repair problem. WDC retains its supervised reconstructed graph and gold-conditioned eligibility upstream.

The comparison freezes original GraphCR, Random Forest, V1 and the direct oracle verifier. The new priority is **evidence strength to the fourth power × support × implied pair exposure ÷ estimated proof cost**. Evidence is the maximum applicable text cosine, fragment-profile cosine, raw similarity or fixed 0.95 normalized identifier agreement. Support is 0.5 plus half the fraction of distinct seed pairs among implied pairs. Cost is the number of distinct positive oracle components in the proposed union minus one, floored at one for ordering. The resolver checks evolving cost, the 20-query join cap and remaining global budget when a candidate is visited. Initial over-cap candidates rank after initially affordable ones. The bank remains static and each original candidate is considered once. These are development design choices without probability calibration or F1-based thresholds. The same new priority is applied to each bank. Legacy A is retained as a ranking control.

Only a connected proof from purchased oracle positives can accept a join. A negative answer rejects it. Fragment membership and retrieval evidence confer no proof. A verified join adds no false-positive pairs relative to the underlying partition when the perfect oracle is an equivalence relation. False positives in that partition can persist, and reducing training supervision can introduce errors relative to full-budget V1.

## Candidate coverage

| Bank | Candidate record pairs | True candidate records | True candidate precision | True candidates across disconnected raw components | Completely correct joins | Joins implying a false pair | Pure-join connected ceiling | Optimistic mean F1 gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 19,600 | 12,658 | 64.58% | 0 | 495 | 1,644 | 12,401 | +0.279 pp |
| B | 2,125,354 | 57,625 | 2.71% | 43,412 | 9,706 | 906,053 | 128,026 | +6.021 pp |
| C | 916,202 | 25,645 | 2.80% | 12,216 | 10,178 | 882,428 | 121,235 | +5.328 pp |

Individual true candidates cover 6.65%, 30.27% and 13.47% of all 190,377 remaining false-negative observations for A, B and C respectively. The pure-join connected ceiling counts the additional true pairs obtained by connecting every reachable pure fragment of the same entity. It ignores label cost, query order and the join cap. The prior A ceiling of +0.3483 pp was looser because it allowed paths through contaminated joins. The CSV and JSON retain both ceiling definitions, separate within-raw and disconnected-raw metrics, and distinguish mixed joins from all-false joins.

| Dataset | A pure-join ceiling | B pure-join ceiling | C pure-join ceiling | A recovered at 200 | B recovered at 200 | C recovered at 200 |
|---|---:|---:|---:|---:|---:|---:|
| Dexter C0 | 12,129 | 105,243 | 103,737 | 1,818 | 2,277 | 2,184 |
| Dexter C50 | 9 | 8,935 | 4,377 | 9 | 142 | 38 |
| Dexter C100 | 0 | 2,805 | 1,972 | 0 | 20 | 35 |
| MusicBrainz | 4 | 10,756 | 10,859 | 4 | 950 | 874 |
| WDC | 259 | 287 | 290 | 259 | 48 | 159 |

The new retrieval channels account for much of the potential recovery in C0 and MusicBrainz. The current proof cap and the 200-label budget leave most of C0's large fragmented entities unrecovered. On C50 and C100, the banks expose true joins, but the ranking puts many false proposals before them. On WDC, the broad banks allocate queries poorly for the small amount of headroom beyond discarded edges.

## Query efficiency

The following replays use the already frozen 2,000-label partitions as incumbents while providing only the first 1,800 purchased labels to the ranking and proof policy. Each column represents a separate simulated budget. These replays isolate candidate and ranking behavior. Their F1 gains do not include the cost of retraining at 1,800 labels.

| Verification cap per graph | A recovered / upper bound | B recovered / upper bound | C recovered / upper bound |
|---:|---:|---:|---:|
| 25 | 340 / 4,660 | 495 / 24,713 | 502 / 23,514 |
| 50 | 633 / 7,262 | 958 / 43,316 | 1,013 / 40,984 |
| 100 | 1,310 / 9,155 | 1,863 / 67,999 | 1,856 / 64,532 |
| 150 | 1,770 / 10,186 | 2,647 / 81,532 | 2,617 / 77,673 |
| 200 | 2,090 / 10,995 | 3,437 / 91,433 | 3,290 / 87,274 |

The post-hoc upper bound lets a perfect policy pick promising joins and spend its queries across true entities with no negative answers. For an entity, the j-th positive answer can join at most j+1 pre-existing proof components. The cross-product it can prove is at most one quarter of the squared total size of the largest j+1 components. The calculation counts prior positive closure, caps each entity by its pure-join ceiling and allocates the query budget across entities by dynamic programming. It relaxes discovery order, attainable positive edges and per-join caps. Bound values greatly overstate attainable recovery.

At 200, A used 1,243 labels across the 13 graphs and recovered 1.68 pairs per label. B and C each used all 2,600 labels and recovered 1.32 and 1.27 pairs per label. The mean conditional F1 gains were +0.144 pp for legacy A, +0.155 pp for reranked A, +0.364 pp for B and +0.388 pp for C. Reranking therefore contributed about +0.011 pp on the fixed A bank in this replay. The larger benefit came from broader retrieval, with most of the extra F1 opportunity concentrated in MusicBrainz. B rejected 595 queried C100 joins on a non-match and C rejected 589, out of 600 labels each. These rejections expose a ranking and candidate precision problem. An abandoned proof still supplies any earlier paid positive answers to the oracle closure.

## Controlled 1,800-label pilots

Two checksum-compatible checkpoints were available. Each row uses the same 1,800-label RF, original resolution and robust V1 partition for its verification alternatives. Pilot arms compare the full-budget incumbent, reduced-budget incumbent, discarded edges, archived expansion and fragment expansion. Reranked A matched legacy A on both configurations.

| Configuration and arm | F1 | Precision | Recall | TP / FP / FN | Verification labels | Accepted / rejected queried joins | Added TP / FP versus 1,800 | TP per label | Net gain vs 2,000 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Dexter C100 0.70, frozen 2,000 | 92.2810% | 98.9074% | 86.4868% | 13,850 / 153 / 2,164 | 0 | — | — | — | 0 |
| Dexter C100 0.70, 1,800 | 92.2021% | 98.8077% | 86.4244% | 13,840 / 167 / 2,174 | 0 | — | 0 / 0 | — | −0.0789 pp |
| Dexter C100 0.70, discarded edges | 92.2021% | 98.8077% | 86.4244% | 13,840 / 167 / 2,174 | 4 | 0 / 4 | 0 / 0 | 0.00 | −0.0789 pp |
| Dexter C100 0.70, archived expansion | 92.2739% | 98.8094% | 86.5493% | 13,860 / 167 / 2,154 | 200 | 2 / 195 | 20 / 0 | 0.10 | −0.0071 pp |
| Dexter C100 0.70, fragment expansion | 92.3062% | 98.8102% | 86.6055% | 13,869 / 167 / 2,145 | 200 | 3 / 192 | 29 / 0 | 0.15 | +0.0251 pp |
| WDC, frozen 2,000 | 98.0400% | 100.0000% | 96.1553% | 7,503 / 0 / 300 | 0 | — | — | — | 0 |
| WDC, 1,800 | 98.0072% | 99.9733% | 96.1169% | 7,500 / 2 / 303 | 0 | — | 0 / 0 | — | −0.0328 pp |
| WDC, discarded edges | 99.7044% | 99.9742% | 99.4361% | 7,759 / 2 / 44 | 140 | 33 / 8 | 259 / 0 | 1.85 | +1.6645 pp |
| WDC, archived expansion | 98.3261% | 99.9735% | 96.7320% | 7,548 / 2 / 255 | 200 | 4 / 183 | 48 / 0 | 0.24 | +0.2861 pp |
| WDC, fragment expansion | 99.0559% | 99.9739% | 98.1546% | 7,659 / 2 / 144 | 200 | 17 / 131 | 159 / 0 | 0.80 | +1.0159 pp |

The original C100 pilot found exactly four proposed discarded-edge joins. The first new answer for each was negative. All four candidate record pairs and their implied true-pair mass were false or zero, respectively. That outcome identifies insufficient candidate coverage as the cause of the unused budget on A. Expanded C100 pilots spent nearly every answer on rejected joins and plateaued around the full-budget baseline. WDC gained from expansion relative to reduced training but lost 100–211 recovered pairs relative to discarded edges, despite spending 60 more labels.

## Audit, computation and continuation

The independent audit verified 39 banks, all 195 budget-curve rows and eight saved pilot proofs. It enumerated the final pilot pair sets, independently traversed oracle-positive paths for every accepted join, checked membership coverage, ledger uniqueness, per-join caps and the full label budget. No pilot added false positives relative to its 1,800-label incumbent. The test suite passed the six original verifier tests and two retrieval-study tests.

The local diagnostic used 443 summed worker seconds across 13 graphs with four single-thread workers and about 376 MiB maximum process peak RAM. These timings include ingestion, the coverage diagnostics and repeat audits. Fragment profile candidate generation took about 70 summed seconds after shared text vectorization. Loading and verifying archived candidates took about three seconds. Both expanded banks were feasible locally. Peak RAM is process high-water memory and includes shared input preparation. It is not a bank-isolated allocation measurement.

Three additional 1,800-label acquisitions would fill the missing representative pilots, one each for Dexter C0 0.70, Dexter C50 0.70 and MusicBrainz 0.40. Comparable full-budget local runs totaled 657 worker seconds for those graphs, about 11 minutes serial before new retrieval and replays. A 52-configuration campaign would require 50 additional acquisitions. Comparable frozen runs imply roughly six local worker-hours for original training and resolution at full budget, including seed-31 features where unavailable and excluding reusable repeat-seed feature generation. Budget roughly another half worker-hour for retrieval and replay if the full analysis is repeated on all four seeds. Actual reduced-budget timings and wall time would depend on sampling, platform and concurrency.

The credible benchmark-wide gain from the current candidate policy is unestablished. The +0.36–0.39 pp conditional replay indicates the scale before any training loss, and the two net pilots vary materially by configuration. The five-variant coverage requirement was met for diagnostics, with end-to-end evidence on two variants. The decisive bottleneck is prioritizing a small set of provable joins within 200 labels. More candidates alone spent queries that had much better uses on WDC. Keep V1 as the final benchmark-wide choice. The investigation ran locally with zero paid VM compute.

## Files and reproduction

- [Candidate comparison CSV](expanded/results/candidate_coverage.csv)
- [Candidate comparison JSON](expanded/results/candidate_coverage.json)
- [Verification-budget curve data](expanded/results/budget_efficiency.csv)
- [Verification-budget curve plot](expanded/results/budget_efficiency.png)
- [Independent audit](expanded/results/independent_audit.json)
- [Dexter C100 pilot](expanded/results/dexter_c100_0.7_31.pilot.json)
- [WDC pilot](expanded/results/wdc_-1_31.pilot.json)

From the project root, use the existing local Python environment.

```powershell
$py = '.\.venv-local\Scripts\python.exe'
$study = 'research/budgeted_verification/expanded'
& $py "$study/study.py" graph dexter_c100_0.7_31
& $py "$study/study.py" pilot dexter_c100_0.7_31
& $py "$study/study.py" summarize
& $py "$study/audit_study.py"
```

The graph command takes one frozen seed-31 graph ID. The summarize command expects all 13 graph results. The compressed banks and pilot traces under `expanded/results` retain record IDs, retrieval masks, paid queries and final memberships.
