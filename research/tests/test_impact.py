import random
import unittest

import networkx as nx
import numpy as np

from run_experiments import pair_metrics
from impact_graphcr import (Group, Oracle, apply_operation, audited_count, cut_between,
                            draw_nonedge, edge_features, repair_operations, run_repair)
from graphCR.data.cluster import Cluster
from graphCR.data.entity import Entity
from graphCR.evaluation.quality.metrics import generate_links, compute_quality_with_edge_sets
from graphCR.feature_generation.graph_construction import filter_links


class ImpactTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.Graph()
        self.graph.add_edge("a", "b", p=.8, core=True, sim=.8)
        self.graph.add_edge("a", "c", p=.3, core=False, sim=.3)
        self.graph.add_edge("c", "d", p=.9, core=True, sim=.9)
        self.prior = .2
        self.gold = dict(a=1, b=1, c=2, d=2)

    def test_complete_cross_cut_audit_recovers_true_count(self):
        cut = cut_between(self.graph, Group.make("ab"), Group.make("cd"), self.prior)
        self.assertEqual(cut.count, 4)
        self.assertAlmostEqual(cut.expected, .9)
        self.assertAlmostEqual(audited_count(self.graph, cut, self.prior, Oracle(self.gold, 4),
                                             np.random.default_rng(31), 4), 0.0)

    def test_cut_sampling_estimator_equals_population_average(self):
        # Exhaust all possible first draws. The mean of the four equally likely
        # corrected totals must equal the true count even with this biased model.
        cut = cut_between(self.graph, Group.make("ab"), Group.make("cd"), self.prior)
        class FixedDraw:
            def choice(self, *args, **kwargs):
                return [self.index]
        rng = FixedDraw()
        estimates = []
        for rng.index in range(cut.count):
            estimates.append(audited_count(self.graph, cut, self.prior,
                                            Oracle(self.gold, 1), rng, 1))
        self.assertAlmostEqual(sum(estimates) / cut.count, 0.0)

    def test_move_cut_and_application(self):
        groups = {"a": Group.make("abc"), "d": Group.make("d")}
        op = next(op for op in repair_operations(0, self.graph, groups, .2)
                  if op.kind == "move" and op.remove.skip == "c")
        self.assertCountEqual([op.remove.draw(i) for i in range(op.remove.count)],
                              [("c", "a"), ("c", "b")])
        self.assertAlmostEqual(op.match_delta, .4)
        apply_operation(op, groups)
        self.assertCountEqual([group.nodes for group in groups.values()], [("a", "b"), ("c", "d")])

    def test_oracle_counts_unique_pairs(self):
        oracle = Oracle(self.gold, 1)
        self.assertEqual(oracle.query("a", "b", "pilot"), 1)
        self.assertEqual(oracle.query("b", "a", "audit"), 1)
        self.assertEqual(oracle.counts, {"pilot": 1})
        with self.assertRaises(RuntimeError):
            oracle.query("a", "c", "audit")

    def test_metric_matches_vendor_pair_sets(self):
        def cluster(ids):
            return Cluster([Entity(u, "s", {}) for u in ids])
        reference = generate_links([cluster("ab"), cluster("cd")])
        prediction = generate_links([cluster("abc"), cluster("d")])
        _, _, tp, p, r, f1 = compute_quality_with_edge_sets(prediction, reference)
        self.assertEqual(pair_metrics([tuple("abc"), ("d",)], self.gold),
                         dict(tp=tp, fp=2, fn=1, precision=p, recall=r, f1=f1))

    def test_core_link_rule_matches_vendor_with_ties(self):
        rng = random.Random(31)
        for _ in range(20):
            graph = nx.Graph()
            nodes = tuple("abcdefgh")
            graph.add_nodes_from(nodes)
            sources = {u: str(rng.randrange(3)) for u in nodes}
            for i, u in enumerate(nodes):
                for v in nodes[i+1:]:
                    if rng.random() < .7:
                        graph.add_edge(u, v, sim=rng.choice([.4, .7, .9]))
            _, cores = filter_links(Cluster([Entity(u, sources[u], {}) for u in nodes]), graph)
            baseline_edges = {tuple(sorted(edge)) for core in cores for edge in core.edges()}
            edges, features = edge_features([graph], sources)
            self.assertEqual(baseline_edges, {edge for edge, row in zip(edges, features) if row[3]})

    def test_nonedge_sampling_and_full_pipeline(self):
        self.assertFalse(self.graph.has_edge(*draw_nonedge(self.graph, tuple(self.graph),
                                                           np.random.default_rng(31))))
        for graphs in ([self.graph], [self.graph.copy(), nx.empty_graph(["e"])]):
            gold = {**self.gold, **({"e": 3} if len(graphs) == 2 else {})}
            oracle = Oracle(gold, 6)
            config = dict(seed=31, observed_pilot=2, missing_pilot=1, trees=32,
                          sweeps=3, audit_sample=2)
            clusters, report = run_repair(graphs, {u: "s" for u in gold}, oracle, config)
            self.assertLessEqual(len(oracle.answers), 6)
            self.assertEqual(sum(len(group) for group in clusters), len(gold))
            self.assertIn("repair_sweeps", report)
            pair_metrics(clusters, gold)
