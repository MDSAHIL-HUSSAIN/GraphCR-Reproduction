# Paper Analysis

## 1. Problem and architecture

GraphCR receives an entity-resolution similarity graph whose connected components are initial record clusters. It filters weak links, builds node and edge metrics, labels only actively selected record pairs through an oracle, trains a Random Forest link classifier, and repairs each component using Algorithm 1's support-driven iterative reassignment.

## 2. Features

The paper numbers PageRank (0), closeness (1), node betweenness (2), clustering coefficient (3), normal-link ratio (4), strong-link ratio (5), similarity (6), bridge (7), edge betweenness (8), complete ratio (9), and weighted degree (10). Node features become edge features through absolute differences at adjacent endpoints; similarity and edge-only metrics are appended. Link categories depend on maximum-similarity relationships between source-specific neighbor groups.

## 3. Active learning

An initial diverse set of 20 edge-feature vectors is selected. At each iteration 100 bootstrap decision-tree classifiers estimate uncertainty `p(1-p)`. The extended strategy averages normalized uncertainty, component-size distribution weight, and cosine-distance diversity. Twenty new labels are acquired per iteration. The perfect oracle answers only selected pairs from ground truth; ground truth remains separately available for evaluation.

## 4. Iterative resolution

Predicted non-match edges identify conflict nodes. Each starts a repaired cluster. Adjacent nodes move only when positive-minus-negative support is positive and strictly exceeds support in their current cluster; ties do not move. Iteration stops when no assignment changes. This strict comparison explains the paper's Figure 3 tie behavior.

## 5. Evaluation protocol

There are 13 graphs: nine Dexter, three MusicBrainz, and one WDC. Core budgets are 1000, 1500, and 2000; all experiments use three repetitions and micro F1. Noise replaces selected edge similarities with random values in [0,1] at ratios 0, 0.1, 0.2, and 0.5. Runtime Table 5 uses budget 2000 and excludes acquisition/setup.

## 6. Complexity

Centrality dominates feature construction: exact node/edge betweenness is roughly O(VE) for unweighted graphs and O(VE + V^2 log V) for weighted Brandes-style computation. Bootstrap selection scales with k classifiers times the unlabeled pool per 20-label iteration. Algorithm 1 can revisit cluster-node adjacencies until convergence; its practical cost is small relative to active learning in Table 5.

## 7. Assumptions and discrepancies

- The paper and README specify initial size 20 and iteration budget 20; `evaluate()` defaults are 10 and 50. The runner passes 20 explicitly.
- The paper states Random Forest as the final classifier, while bootstrap uncertainty uses decision trees in source.
- `evaluate()` seeds NumPy to 31 internally and did not seed Python's `random`, which controls noise. The instrumentation exposes and seeds both.
- The repository contains no license file and no ready WDC graph.
- Four of eight feature combinations and several baseline implementations are not published.
