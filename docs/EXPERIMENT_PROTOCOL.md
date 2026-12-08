# Experiment Protocol

The generated manifest enumerates individual repetitions with seeds 31, 41, and 59. Each row includes the paper target, graph path/checksum, feature combination, strategy, initial size 20, budget, iteration size 20, k=100, oracle, noise, baseline, seed, repetition, dependencies, status, expected artifact, and SHA-256 configuration hash.

E01 validates 13 graphs. E02 plans 8 combinations across 13 graphs, 3 budgets, and 3 repetitions, while explicitly blocking the four unpublished combinations. E03 contains 234 active-learning runs. E04 contains the Table 4 perfect-oracle runs and all Figure 6 perfect-oracle runs. E05 compares ten methods across all graphs and repetitions. E06 is generated from completed E05 outputs with Autorank's Bayesian signed-rank analysis, effect-size ROPE, and 95% decision threshold. E07 contains 468 noise runs. E08 performs three controlled budget-2000 repetitions per graph.

Zero-noise results may be reused only when every configuration field and the configuration hash match. Micro-F1 is pairwise over links implied by cluster transitive closure. Individual repetitions are saved before aggregation.
