# Budget-matched post-V1 merge verification

The primary comparison measures whether moving up to 200 of GraphCR's 2,000 labels from original active learning to direct post-V1 verification improves final pairwise micro-F1.

| Arm | Original GraphCR learning | Robust V1 | Direct verification |
|---|---:|---|---:|
| A | 2,000 cached labels | Frozen result | 0 |
| B | 1,800 labels | Frozen method on the new RF and incumbent | 0 |
| C | Shares B's complete run | Shares B's partition | Up to 200 labels |

C minus A is the primary effect at the same budget ceiling. B minus A measures the cost of reducing the training budget. C minus B measures the value of direct verification. Report unspent labels explicitly. Original acquisition runs once at 1,800 labels per graph and seed under a separate ledger. It may select a different final batch, so the protocol runs the original acquisition rule with the new cap. Cached arm A is checked against the frozen release. Existing feature captures are reused when byte checksums and component ordering agree. WDC still has supervised graph construction and gold-conditioned eligibility upstream.

## Candidate discovery and verification

The candidate bank contains one representative discarded raw edge per pair of V1 fragments in different filtered components. The largest raw similarity determines the representative and the static query order. Similarity ranks proposals and provides no evidence for acceptance. This version tests recovery from existing graph evidence and cannot recover pairs disconnected in the raw graph. It does not read attributes, CPAL artifacts or V2 evidence.

Each proposed join of current groups introduces all of their Cartesian product pairs. The verifier initializes a positive equivalence relation from purchased training labels. A known cross-group non-match vetoes the join. Starting with the candidate edge, the verifier queries unresolved cross-group links in a deterministic spanning tree and stops at the first non-match. It accepts only if every record in the union belongs to one connected component of positive **oracle** answers. V1 membership does not count as a positive answer. For a perfect equivalence oracle this proves every added pair, and preserves all of B's existing pair predictions. As a result, C can raise recall without adding false positives relative to B. C can still lose to A when the displaced labels were more valuable.

If the union contains \(k\) distinct oracle-positive components, an all-positive proof requires \(k-1\) paid answers. The protocol caps that cost at 20 per join and 200 across the graph. It skips unaffordable proposals and can accept a zero-cost proof after reaching the cap. Candidate processing is a single pass over static edges; each accepted join changes the groups seen by later proposals. Completed decisions can be replayed from saved labels. The method assumes a perfect oracle and does not repair false positives already present in B. The cap and candidate order are initial design choices, with no calibration against unrestricted ground truth.

The coverage diagnostic calculates the true pair mass between directly linked fragments and an optimistic ceiling after connecting all candidate-linked fragments. The ceiling ignores eligibility, the budget and false-positive risk. Ground truth enters those diagnostics only after candidate discovery. Estimated headroom therefore should not be read as achievable performance.

## Local commands

Run from the GraphCR-Reproduction directory. Seed 31 is development. Seeds 41, 59 and 71 use the same protocol on known benchmarks.

```powershell
$py = '.\.venv-local\Scripts\python.exe'
$module = 'research/budgeted_verification'
& $py "$module/test_verification.py" -v
& $py "$module/run.py" list
& $py "$module/run.py" coverage --seed 31
& $py "$module/run.py" run dexter_c100_0.7_31
& $py "$module/run.py" audit dexter_c100_0.7_31
& $py "$module/report.py" --partial
```

Use `run.py run --seed 31` to execute all 13 development configurations. The same command with seed 41, 59 or 71 runs that repeat. An output root can be set with `--out`. Completed jobs and learning checkpoints are reused after hash validation. The ledger, RF classifier, predictions as partitions, refinement decisions, candidate bank, verification trace and metrics are stored under that output root. The report replays completed jobs before aggregating their comparisons. Use `report.py` without `--partial` to require all 52 jobs.
