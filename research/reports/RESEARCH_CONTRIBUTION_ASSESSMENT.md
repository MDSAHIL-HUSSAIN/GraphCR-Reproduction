# Impact GraphCR contribution assessment

The v0.1.0 architecture improved on its own core-only initialization in all 13 configurations. The candidate-generation, model-only decisions and cut audits all operated together. The study does not isolate which of these explains the improvement, and the system as a whole showed a consistent deficit against the published GraphCR reference.

The system-level F1 hypothesis is unsupported by this Phase A result. The narrower hypothesis that oracle correction improves the decisions made by an otherwise identical repair algorithm remains untested. A same-budget, same-query-frame control is required to isolate it. One possible later study would hold the model and repair candidates fixed and compare targeted residual audits with an equal number of non-targeted queries. Any follow-up should address the oversized-cluster failure before committing to the three-seed confirmation of a revised method.

No confirmation or ablation was started. The negative results, exact inputs, method version, and published reference remain separate and available for future analysis.
