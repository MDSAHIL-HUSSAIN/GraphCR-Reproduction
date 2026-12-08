"""Select uncertain GraphCR edges by their effect on provisional repair."""
from collections import Counter, defaultdict
import inspect
from math import comb
from time import perf_counter

import numpy as np

from graphCR.active_learning import classification
from graphCR.active_learning.selection_methods import bootstrap
from graphCR.feature_generation.constant import FEATURE_VECTOR


def indexed_support_repair():
    """Index conflict membership in a private copy of the frozen vendor routine."""
    original = classification.handle_cluster_by_edges_with_support
    source = inspect.getsource(original)
    empty = "confl_edges = []"
    append = "confl_edges.append((u, v))"
    if source.count(empty) != 1 or source.count(append) != 1:
        raise RuntimeError("Unexpected vendor repair source")
    # Conflict edges are only appended and tested for membership. They are
    # never iterated, so the graph and cluster processing order is preserved.
    source = source.replace(empty, "confl_edges = set()").replace(append, "confl_edges.add((u, v))")
    namespace = dict(vars(classification))
    exec(compile(source, inspect.getsourcefile(original), "exec"), namespace)
    return namespace[original.__name__]


repair_with_index = indexed_support_repair()


def changed_pairs(match, nonmatch):
    """Count pairs on which two partitions differ without enumerating pairs."""
    if len(match) != len(nonmatch):
        raise ValueError("Partitions must have the same record population")

    def within(groups):
        return sum(comb(count, 2) for count in Counter(groups).values())

    return within(match) + within(nonmatch) - 2 * within(zip(match, nonmatch))


class FixedPredictions:
    """Adapter for the vendor repair's model.predict call."""

    def __init__(self, labels):
        self.labels = labels

    def predict(self, features):
        if len(features) != len(self.labels):
            raise ValueError("The component's edge order changed")
        return self.labels


class ProvisionalRepair:
    def __init__(self, graph, cluster, committee):
        self.graph = graph
        self.cluster = cluster
        edges = list(graph.edges(data=True))
        features = np.asarray([data[FEATURE_VECTOR] for _, _, data in edges])
        self.predictions = (2 * bootstrap._aggregate_predictions(committee, features)
                            > len(committee)).astype(np.int8)

    def assignment(self, edge, label):
        predictions = self.predictions.copy()
        predictions[edge] = label
        groups = repair_with_index(
            FixedPredictions(predictions), self.cluster, self.graph)
        owners = {}
        for i, group in enumerate(groups):
            for node in group.entities:
                if node in owners or node not in self.graph:
                    raise ValueError("Invalid provisional GraphCR partition")
                owners[node] = i
        return tuple(owners.get(node, i) for i, node in enumerate(self.graph, start=len(groups)))

    def impact(self, edge):
        return changed_pairs(self.assignment(edge, 1), self.assignment(edge, 0))


class PartitionAwareSelector:
    def __init__(self, components, shortlist_multiplier):
        if shortlist_multiplier < 2:
            raise ValueError("A reranking shortlist must exceed the batch size")
        self.components = components
        self.multiplier = shortlist_multiplier
        self.rounds = []
        self.locations = None
        self.previous_impacts = {}

    def locate_representatives(self):
        # GraphCR queries the first occurrence of each exact feature vector.
        # Mirror the original component and edge traversal, including duplicate rows.
        locations = {}
        for i, (graph, _) in enumerate(self.components):
            for j, (u, v, data) in enumerate(graph.edges(data=True)):
                locations.setdefault(tuple(data[FEATURE_VECTOR]), (i, j, tuple(sorted((u, v)))))
        return locations

    def select(self, model_type, training_features, labels, pool, unused, members, batch_size, *extra):
        started = perf_counter()
        committee = []
        for _ in range(members):
            model = classification.get_model(model_type)
            sample = np.random.choice(len(training_features), len(training_features), replace=True)
            model.fit(training_features[sample], labels[sample])
            committee.append(model)
        votes = bootstrap._aggregate_predictions(committee, pool) / len(committee)
        uncertainty = votes * (1 - votes)
        shortlist = np.argsort(-uncertainty, kind="stable")[:batch_size * self.multiplier]
        if self.locations is None:
            self.locations = self.locate_representatives()

        by_component = defaultdict(list)
        impacts = {}
        pairs = {}
        for row in shortlist:
            index = int(row)
            component, edge, pair = self.locations[tuple(pool[index])]
            pairs[index] = pair
            impacts[index] = 0
            if uncertainty[index] > 0:
                by_component[component].append((index, edge))
        counterfactual_started = perf_counter()
        previous, self.previous_impacts = self.previous_impacts, {}
        evaluated = cached = 0
        for component, candidates in by_component.items():
            graph, cluster = self.components[component]
            repair = ProvisionalRepair(graph, cluster, committee)
            # The input graph/ordering is fixed. A complete identical prediction
            # vector makes both forced-label counterfactuals identical.
            state = repair.predictions.tobytes()
            old_state, old_impacts = previous.get(component, (None, {}))
            values = {}
            for index, edge in candidates:
                if old_state == state and edge in old_impacts:
                    impacts[index] = old_impacts[edge]
                    cached += 1
                else:
                    impacts[index] = repair.impact(edge)
                    evaluated += 1
                values[edge] = impacts[index]
            self.previous_impacts[component] = state, values
        counterfactual_seconds = perf_counter() - counterfactual_started

        scores = {i: float(uncertainty[i] * (1 + np.log1p(impact)))
                  for i, impact in impacts.items()}
        selected = sorted(impacts, key=lambda i: (-scores[i], -uncertainty[i], i))[:batch_size]
        self.rounds.append({
            "shortlist": len(shortlist),
            "simulated_edges": evaluated,
            "cached_counterfactuals": cached,
            "counterfactual_seconds": counterfactual_seconds,
            "seconds": perf_counter() - started,
            "selected": [
                {"pair": pairs[i], "disagreement": float(uncertainty[i]),
                 "changed_pairs": impacts[i], "score": scores[i]} for i in selected
            ],
        })
        # The frozen training loop consumes only the returned index list.
        return (selected,)

