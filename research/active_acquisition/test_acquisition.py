import unittest
from unittest.mock import patch

import numpy as np

from experiment import use_acquisition
import graphcr_incumbent as incumbent
from graphCR.active_learning import classification, constant as al_const
from graphCR.active_learning.selection_methods import bootstrap
from graphCR.data.cluster import Cluster
from graphCR.data.entity import Entity
from graphCR.feature_generation.constant import FEATURE_VECTOR
import networkx as nx
from selector import FixedPredictions, PartitionAwareSelector, ProvisionalRepair, changed_pairs, repair_with_index


def component(prefix, weights):
    graph = nx.Graph()
    for i, weight in enumerate(weights):
        graph.add_edge(f"{prefix}{i:02}", f"{prefix}{i+1:02}",
                       **{FEATURE_VECTOR: np.asarray([weight, 1-weight])})
    entities = [Entity(node, "source", properties={}) for node in graph]
    return graph, Cluster(entities)


class PositiveVoter:
    def predict(self, features):
        return np.ones(len(features), dtype=np.int8)


class AcquisitionTests(unittest.TestCase):
    def test_indexed_repair_preserves_vendor_partitions(self):
        graph, cluster = component("n", [.1, .2, .3, .4, .55, .6])
        for u, v in (("n00", "n03"), ("n02", "n05"), ("n00", "n05")):
            graph.add_edge(u, v, **{FEATURE_VECTOR: np.asarray([.5, .5])})
        random = np.random.default_rng(57)
        for _ in range(24):
            labels = random.integers(0, 2, graph.number_of_edges())
            model = FixedPredictions(labels)
            expected = classification.handle_cluster_by_edges_with_support(model, cluster, graph)
            actual = repair_with_index(model, cluster, graph)
            self.assertEqual([list(c.entities) for c in actual], [list(c.entities) for c in expected])

    def test_pair_impact_matches_explicit_co_membership(self):
        a, b = (0, 0, 2, 2, 2), (5, 5, 5, 6, 6)
        reference = sum((a[i] == a[j]) != (b[i] == b[j])
                        for i in range(len(a)) for j in range(i))
        self.assertEqual(changed_pairs(a, b), reference)
        self.assertEqual(changed_pairs((4, 4, 1), (0, 0, 3)), 0)

    def test_vendor_counterfactual_counts_transitively_changed_pairs(self):
        graph, cluster = component("n", [0.1, 0.4, 0.6])
        repair = ProvisionalRepair(graph, cluster, [PositiveVoter()])
        self.assertEqual(repair.impact(1), 4)
        self.assertEqual(len(cluster.entities), 4)

    def test_equal_disagreement_prioritizes_larger_partition_change(self):
        small = component("a", [0.1])
        large = component("b", [0.2, 0.3, 0.4])
        selector = PartitionAwareSelector([small, large], 2)
        pool = np.asarray([[.1, .9], [.3, .7]])
        metrics = iter([np.asarray([1, 1]), np.asarray([2]), np.asarray([2, 2, 2])])
        with patch.object(bootstrap, "_aggregate_predictions", side_effect=lambda *args: next(metrics)):
            selected = selector.select(al_const.DECISION_TREE, pool, np.asarray([0, 1]), pool,
                                       np.zeros(2), 2, 1)[-1]
        self.assertEqual(selected, [1])
        self.assertEqual(selector.rounds[0]["selected"][0]["changed_pairs"], 4)

    def test_frozen_pipeline_runs_both_policies_with_same_warm_start_and_budget(self):
        parts = [component("a", [.02, .09, .11, .25, .31, .40, .44]),
                 component("b", [.53, .62, .71, .75, .86, .89, .96, .99])]
        entities = {u: e for _, cl in parts for u, e in cl.entities.items()}
        config = {"selection_strategy": "bootstrap_comb", "initial_training_size": 2,
                  "iteration_budget": 2, "bootstrap_classifier_count": 5}
        answers = {}
        for policy in ("original", "partition_aware"):
            incumbent.seed_learning(31)
            oracle = incumbent.OracleLedger(lambda u, v: u.startswith("b"), 8)
            selector = PartitionAwareSelector(parts, 2)
            warm_start = []
            with use_acquisition(incumbent, parts, policy, selector, oracle, warm_start):
                regions, metadata = incumbent.make_regions(entities, [], [], config, oracle)
            self.assertEqual(len(oracle.answers), 8)
            self.assertEqual(metadata["training_rows"], 8)
            self.assertEqual({u for region in regions for u in region.nodes}, set(entities))
            if policy == "partition_aware":
                self.assertEqual(sum(len(row["selected"]) for row in selector.rounds), 6)
            answers[policy] = warm_start
        self.assertEqual(answers["original"], answers["partition_aware"])


if __name__ == "__main__":
    unittest.main()

