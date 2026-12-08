from collections import Counter
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

from run_partition_refinement import compare, plan
from graphcr_incumbent import OracleLedger, make_regions, train_incumbent, seed_learning
from partition_refinement import (DEFAULT_MODELS, Region, make_bank, paired_gain,
                                  refine, pair_count, intersection_count)
from graphCR.data.cluster import Cluster
from graphCR.data.entity import Entity
from graphCR.feature_generation.constant import FEATURE_VECTOR


class RefinementTests(unittest.TestCase):
    def test_direct_paired_f1_delta_matches_pair_sets(self):
        base = (0, 0, 0, 0)
        new = (0, 0, 1, 1)
        truths = ((0, 0, 1, 1), (0, 0, 0, 0))
        p = pair_count(base)
        m = pair_count(new)
        t = np.array([pair_count(z) for z in truths])
        tp = np.array([intersection_count(base, z) for z in truths])
        tp_new = np.array([intersection_count(new, z) for z in truths])
        np.testing.assert_allclose(paired_gain(p, tp, t, m-p, tp_new-tp),
                                   2 * tp_new / (m+t) - 2 * tp / (p+t))
        np.testing.assert_equal(paired_gain(0, np.array([0]), np.array([0]), 0, 0), [0])

    def test_multiway_split_in_heuristic_bank(self):
        nodes = tuple("abcdef")
        observed = ((0, 1, .98), (2, 3, .98), (4, 5, .98), (1, 2, .03), (3, 4, .03))
        known = ((0, 1, 1), (2, 3, 1), (4, 5, 1), (1, 2, 0), (3, 4, 0))
        region = Region(nodes, (0,) * 6, observed, known)
        result, log = refine((region,), 31, exact_limit=2)
        self.assertCountEqual(result, [tuple("ab"), tuple("cd"), tuple("ef")])
        self.assertEqual(log["edits"][0]["clusters_after"], 3)
        self.assertTrue(all(g > 0 for g in log["edits"][0]["model_gains"]))

    def test_merges_fragments_with_convincing_evidence(self):
        region = Region(tuple("abc"), (0, 0, 1), ((0, 1, 1.0), (1, 2, 1.0)),
                        ((1, 2, 1), (0, 1, 1)))
        result, _ = refine((region,), 31)
        self.assertEqual(result, [tuple("abc")])

    def test_model_disagreement_preserves_incumbent(self):
        region = Region(tuple("ab"), (0, 1), ((0, 1, .51),), ())
        with patch("partition_refinement.make_bank", return_value=(
                ((0, 0), (0, 1)), [[0, 1], [1, 0], [0, 1]])):
            robust, _ = refine((region,), 31)
            single, _ = refine((region,), 31, criterion="single")
        self.assertEqual(robust, [("a",), ("b",)])
        self.assertEqual(single, [("a", "b")])

    def test_known_negative_constraints_and_missing_edge_connectivity(self):
        region = Region(tuple("abc"), (0, 0, 0), ((0, 1, .8), (1, 2, .8)),
                        ((1, 2, 0),))
        alternatives, weights = make_bank(region, DEFAULT_MODELS, np.random.default_rng(31), 5, 2)
        self.assertTrue(all(p[1] != p[2] for p in alternatives))
        self.assertTrue(all(p[0] != p[2] for p in alternatives))
        np.testing.assert_allclose([p.sum() for p in weights], [1, 1, 1])

    def test_inconsistent_ledger_is_rejected(self):
        region = Region(tuple("abc"), (0, 0, 0), (), ((0, 1, 1), (1, 2, 1), (0, 2, 0)))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            refine([region], 31)

    def test_graphcr_seed_retries_charge_actual_queries(self):
        graph = nx.Graph()
        for i in range(6):
            graph.add_edge(str(i), str(i+1), **{FEATURE_VECTOR: np.array([i, 1.0])})
        truth = lambda u, v: int(u) >= 2
        ledger = OracleLedger(truth, 4)
        config = dict(selection_strategy="bootstrap", initial_training_size=2, iteration_budget=2,
                      bootstrap_classifier_count=2)
        with patch("graphcr_incumbent.farthest_first_selection.graipher",
                   side_effect=(np.array([0, 1]), np.array([2, 3]))):
            _, review = train_incumbent([graph], config, ledger)
        self.assertEqual(len(ledger.answers), 4)
        self.assertEqual(Counter(ledger.answers.values()), {0: 2, 1: 2})
        self.assertEqual(ledger.ask("1", "0"), 0)
        with self.assertRaises(RuntimeError):
            ledger.ask("4", "5")
        self.assertEqual(review["training_rows"], 4)

    def test_tiny_paired_pipeline_uses_vendor_features_and_same_ledger(self):
        seed_learning(31)
        nodes = tuple("abcdefg")
        entities = {u: Entity(u, u, properties={}) for u in nodes}
        graph = nx.Graph()
        graph.add_weighted_edges_from([("a", "b", .99), ("b", "c", .4),
                                       ("c", "d", .98), ("d", "e", .3),
                                       ("e", "f", .97)], weight="sim")
        gold = dict(a=1, b=1, c=2, d=2, e=3, f=3, g=4)
        ledger = OracleLedger(lambda u, v: gold[u] == gold[v], 5)
        job = plan()[0]
        job.update(initial_training_size=2, iteration_budget=2, bootstrap_classifier_count=2,
                   selection_strategy="bootstrap")
        regions, _ = make_regions(entities, [graph], [Cluster(list(entities[u] for u in graph))],
                                  job, ledger)
        before = dict(ledger.answers)
        result, partitions, logs = compare(job, regions, len(before), gold)
        self.assertEqual(before, ledger.answers)
        self.assertLessEqual(result["labels_used"], 5)
        self.assertEqual(result["refinement_oracle_queries"], 0)
        for partition in partitions.values():
            self.assertCountEqual([u for group in partition for u in group], nodes)
        self.assertEqual(logs["robust"]["criterion"], "robust")
        self.assertEqual(logs["single_model"]["criterion"], "single")

    def test_plan_covers_all_original_inputs(self):
        jobs = plan()
        self.assertEqual(len(jobs), 13)
        self.assertEqual(len({job["input_graph"] for job in jobs}), 13)
        self.assertTrue(all(job["config"]["labeling_budget"] == 2000
                            and job["noise_ratio"] == 0 and job["oracle_type"] == "perfect"
                            for job in jobs))
