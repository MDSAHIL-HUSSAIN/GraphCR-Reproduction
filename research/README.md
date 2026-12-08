# Impact GraphCR

The separate follow-up architecture is described in [GraphCR-anchored partition refinement](PARTITION_REFINEMENT.md). The documentation below refers to the original Impact GraphCR experiment.

This directory contains the independent model-assisted repair experiment. See [the method](PROPOSED_METHODOLOGY.md) for the estimator and decision rule, [the literature review](LITERATURE_REVIEW.md) for prior work, and [the handoff](RESEARCH_HANDOFF.md) for launch and monitoring.

Run the focused tests from the project root using the existing Windows environment.

```powershell
$env:PYTHONPATH = 'research'
\.venv-local\Scripts\python.exe -m unittest discover -s research/tests -v
```

Each successful experiment saves a metrics shard and an artifact shard with the predicted partition, queried labels and audited decision summaries. The published reference is separate in `results/published_graphcr_reference.csv`. Reports and figures should be produced after the relevant evaluation completes.
