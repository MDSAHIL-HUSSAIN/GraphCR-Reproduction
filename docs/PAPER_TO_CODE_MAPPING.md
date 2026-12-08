# Paper-to-Code Mapping

| Paper element | Official implementation | Notes |
|---|---|---|
| Section 4.1 node metrics | `graphCR/feature_generation/graph_feature_generation.py::generate_features` | PageRank, weighted closeness/betweenness, clustering, weighted degree |
| Link ratios | `graph_feature_generation.py::link_category_feature` | Appends normal and strong ratios |
| Edge transformation | `graph_feature_generation.py::edge_feature_generation` | Absolute endpoint differences, similarity, bridge, edge betweenness, complete ratio |
| Weak-link filtering | `graphCR/feature_generation/graph_construction.py::filter_links` | Retains normal/strong mutual-maximum links |
| Bootstrap uncertainty, Eq. 3 | `graphCR/active_learning/selection_methods/bootstrap.py::bootstrap_selection_edge_wise` | 100 classifiers supplied by caller |
| Extended informativeness | `bootstrap.py::bootstrap_cluster_size_selection_edge_wise` | Uncertainty, size weight, cosine diversity averaged |
| Initial selection | `graphCR/active_learning/selection_methods/farthest_first_selection.py::graipher` | Called until both classes occur |
| Perfect oracle | `graphCR/evaluation/al_famer.py::evaluate` | Uses `unique_labels` only at selected indices |
| Final Random Forest | `graphCR/active_learning/classification.py::train_by_numpy_edges` | Randomized hyperparameter search |
| Algorithm 1 | `classification.py::handle_cluster_by_edges_with_support` and `compute_support` | Strict support improvement preserves ties |
| Micro pairwise metrics | `graphCR/evaluation/quality/metrics.py` | Pair links include cluster transitive closure |
| Experiment entry point | `graphCR/evaluation/al_famer.py::evaluate` | Used by manifest runner |

All paths above are relative to the preserved official checkout. Instrumented changes are documented separately.
