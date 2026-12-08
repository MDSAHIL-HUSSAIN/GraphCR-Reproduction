"""Budget-accounted adapter for the original GraphCR perfect-oracle path."""

from __future__ import annotations

from collections import defaultdict
import random

import numpy as np

from graphCR.active_learning import classification, constant as al_const, distribution_analyis
from graphCR.active_learning.selection_methods import bootstrap, farthest_first_selection
from graphCR.feature_generation import graph_construction, graph_feature_generation, constant
from partition_refinement import Region, canonical


class OracleLedger:
    """Memoize authorized queries. No other parts of the learner see the reference."""

    def __init__(self, answer, limit):
        self._answer = answer
        self.limit = limit
        self.answers = {}

    @property
    def remaining(self):
        return self.limit - len(self.answers)

    def ask(self, u, v):
        if u == v:
            raise ValueError("Cannot query a self pair")
        key = tuple(sorted((u, v)))
        if key not in self.answers:
            if not self.remaining:
                raise RuntimeError("GraphCR query budget exhausted")
            self.answers[key] = int(self._answer(u, v))
        return self.answers[key]


def observed_components(graphs, clusters, config):
    for graph, cluster in zip(graphs, clusters):
        filtered_clusters, filtered_graphs = graph_construction.filter_links(cluster, graph)
        for filtered, subgraph in zip(filtered_clusters, filtered_graphs):
            if len(subgraph) < 2:
                continue
            graph_feature_generation.generate_features(subgraph, filtered, config["graph_features"])
            graph_feature_generation.link_category_feature(filtered, subgraph)
            graph_feature_generation.edge_feature_generation(subgraph, config["edge_features"])
            yield subgraph, filtered


def train_incumbent(graphs, config, oracle):
    """Use vendor feature deduplication, bootstrap acquisition and RF training.

    Gold access happens after selecting representative rows. Seed probes abandoned
    by the upstream two-class initialization still count toward the shared cap.
    """
    x, _, edge_graph_index, pair_ids = classification.generate_edge_training_data(graphs)
    distinct, representatives = np.unique(x, return_index=True, axis=0)
    ids = [pair_ids[i] for i in representatives]
    strategy = config["selection_strategy"]
    if strategy not in {"bootstrap", "bootstrap_comb"}:
        raise ValueError(f"Unsupported selection strategy: {strategy}")
    if strategy == "bootstrap_comb":
        pool_graphs = [graphs[i] for row in distinct for i in edge_graph_index[str(row)]]
        max_nodes = max(map(len, pool_graphs))
        expected, bins = distribution_analyis.get_node_distribution(pool_graphs, max_nodes)
        del pool_graphs
    row_ids = np.arange(len(distinct))
    warm_size = min(len(distinct), config["initial_training_size"], oracle.limit)
    training, answers = [], []
    tried = {}
    # Match the vendor's ordinary seeding, with a bounded fallback for degenerate pools.
    for _ in range(64):
        if oracle.remaining < warm_size:
            break
        selected = farthest_first_selection.graipher(distinct, warm_size)
        labels = [oracle.ask(*ids[int(i)]) for i in selected]
        tried.update(zip(selected.tolist(), labels))
        if len(set(labels)) > 1:
            training, answers = selected.tolist(), labels
            break
        if len(tried) == len(ids):
            break
    fallback_seed = not training
    if fallback_seed:
        training, answers = list(tried), list(tried.values())
    pool = np.delete(row_ids, training)
    # If the upstream initialization cannot find both classes, keep probing in
    # deterministic feature order, respecting the same global oracle limit.
    while len(set(answers)) < 2 and len(pool) and oracle.remaining:
        i = int(pool[0])
        training.append(i)
        answers.append(oracle.ask(*ids[i]))
        pool = pool[1:]
    while len(pool) and oracle.remaining and len(training) < oracle.limit:
        count = min(config["iteration_budget"], oracle.remaining,
                    oracle.limit - len(training), len(pool))
        # The vendor selectors only index this vector after scoring.
        unlabeled = np.zeros(len(pool), dtype=int)
        args = (al_const.DECISION_TREE, distinct[training], np.asarray(answers),
                distinct[pool], unlabeled, config["bootstrap_classifier_count"], count)
        if strategy == "bootstrap_comb":
            training_graphs = [graphs[i] for k in training for i in edge_graph_index[str(distinct[k])]]
            current, _ = distribution_analyis.get_node_distribution(training_graphs, max_nodes)
            selected = bootstrap.bootstrap_cluster_size_selection_edge_wise(
                *args, edge_graph_index, graphs, expected, current, bins)[-1]
        else:
            selected = bootstrap.bootstrap_selection_edge_wise(*args)[-1]
        if not len(selected):
            raise RuntimeError("GraphCR selector did not advance")
        for i in pool[selected]:
            i = int(i)
            training.append(i)
            answers.append(oracle.ask(*ids[i]))
        pool = np.delete(pool, selected)
    if not answers:
        raise ValueError("No training labels available")
    counts = np.bincount(answers, minlength=2)
    if min(counts) >= 5:
        model = classification.train_by_numpy_edges(distinct[training], np.asarray(answers),
                                                    al_const.RANDOM_FOREST, False)
        fallback_model = False
    else:
        # The upstream five-fold search is not defined for these small training pools.
        model = classification.get_model(al_const.RANDOM_FOREST)
        model.fit(distinct[training], np.asarray(answers))
        fallback_model = True
    return model, {"training_rows": len(training), "seed_fallback": fallback_seed,
                   "model_search_fallback": fallback_model}


def make_regions(entities, graphs, clusters, config, oracle):
    components = list(observed_components(graphs, clusters, config))
    if not components:
        return [Region((u,), (0,), (), ()) for u in sorted(entities)], {"training_rows": 0}
    model, metadata = train_incumbent([graph for graph, _ in components], config, oracle)
    regions = []
    seen = set()
    positive_column = list(model.classes_).index(1) if 1 in model.classes_ else None
    for graph, cluster in components:
        repaired = classification.handle_cluster_by_edges_with_support(model, cluster, graph)
        nodes = tuple(sorted(graph))
        if seen.intersection(nodes):
            raise ValueError("GraphCR returned overlapping filtered components")
        seen.update(nodes)
        pos = {u: i for i, u in enumerate(nodes)}
        incumbent = {}
        for i, group in enumerate(repaired):
            for u in group.entities:
                if u in incumbent or u not in pos:
                    raise ValueError("GraphCR repair did not return disjoint in-component groups")
                incumbent[u] = i
        for j, u in enumerate(nodes, start=len(repaired)):
            incumbent.setdefault(u, j)
        edges = []
        labels = []
        records = list(graph.edges(data=True))
        for start in range(0, len(records), 4096):
            batch = records[start:start + 4096]
            if positive_column is None:
                scores = np.zeros(len(batch))
            else:
                scores = model.predict_proba(np.asarray([d[constant.FEATURE_VECTOR]
                                                         for _, _, d in batch]))[:, positive_column]
            for (u, v, _), p in zip(batch, scores):
                if u == v:
                    continue
                edges.append((pos[u], pos[v], float(p)))
                key = tuple(sorted((u, v)))
                if key in oracle.answers:
                    labels.append((pos[u], pos[v], oracle.answers[key]))
        regions.append(Region(nodes, canonical(incumbent[u] for u in nodes), tuple(edges),
                              tuple(labels)))
    regions.extend(Region((u,), (0,), (), ()) for u in sorted(set(entities) - seen))
    return regions, metadata


def incumbent_partition(regions):
    partition = []
    for region in regions:
        groups = defaultdict(list)
        for u, label in zip(region.nodes, region.incumbent):
            groups[label].append(u)
        partition.extend(tuple(group) for group in groups.values())
    return partition


def seed_learning(seed):
    np.random.seed(seed)
    random.seed(seed)
