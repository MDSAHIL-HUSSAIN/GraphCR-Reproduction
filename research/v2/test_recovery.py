"""Regression checks for merge arithmetic, constraints and frozen cache adapters."""
from itertools import combinations, product
import random
import unittest

from inputs import project
from recovery import ARMS, Link, recover


def run(sizes, bank, vetoes=(), arm="f1", budget=100000):
    decisions = []
    groups, trace, rejected = recover(sizes, bank, vetoes, arm,
                                     {"tau": .5, "max_group_added_pairs":budget}, decisions.append)
    return {frozenset(g) for g in groups}, trace, rejected


class TestRecovery(unittest.TestCase):
    def test_four_fragments_reunite(self):
        sizes = [5]*4
        bank = {p:Link(23,25,.92) for p in combinations(range(4),2)}
        groups, trace, _ = run(sizes,bank)
        self.assertEqual(groups,{frozenset(range(4))})
        self.assertEqual(sum(e["pairs"] for e in trace),150)

    def test_transitive_weak_link_and_unknown(self):
        for weak in (None, .08):
            bank = {(0,1):Link(.96,1,.96),(1,2):Link(.94,1,.94)}
            if weak is not None:
                bank[0,2] = Link(weak,1,weak)
            groups, trace, rejected = run([1]*3,bank)
            self.assertEqual(groups,{frozenset({0,1}),frozenset({2})})
            self.assertEqual(len(trace),1)
            self.assertIn("incomplete_evidence" if weak is None else "fragment_consistency",rejected)

    def test_veto_propagates_and_caps_exposure(self):
        bank = {p:Link(.95,1,.95) for p in combinations(range(3),2)}
        groups, trace, rejected = run([1]*3,bank,[(0,2)])
        self.assertEqual(len(trace),1)
        self.assertIn("known_nonmatch",rejected)
        groups, trace, rejected = run([1]*3,bank,budget=2)
        self.assertEqual(len(trace),1)
        self.assertIn("pair_exposure_budget",rejected)

    def test_dynamic_order_matches_brute_force(self):
        for seed in range(40):
            rng = random.Random(seed)
            sizes = [rng.randint(1,12) for _ in range(12)]
            bank = {}
            for a,b in combinations(range(len(sizes)),2):
                q = rng.uniform(.35,1)
                if rng.random() < .85:
                    bank[a,b] = Link(sizes[a]*sizes[b]*q,sizes[a]*sizes[b],q)
            for arm in ARMS:
                _, history, _ = run(sizes,bank,arm=arm)
                active = {i:(i,) for i in range(len(sizes))}
                predicted = sum(s*(s-1)//2 for s in sizes)
                for event in history:
                    choices = []
                    for a,b in combinations(sorted(active),2):
                        links = [bank.get(tuple(sorted((x,y))), Link(0,0,0))
                                 for x,y in product(active[a],active[b])]
                        m = sum(sizes[x]*sizes[y] for x,y in product(active[a],active[b]))
                        e = sum(link.mass for link in links)
                        if e*2<=m or (arm!="average" and min(link.floor for link in links)<=.5):
                            continue
                        score = (e/m if "average" in arm else
                                 2*e-m if arm=="signed" else (2*e-m)/(2*predicted+m))
                        choices.append((-score,a,b))
                    self.assertEqual((event["left"],event["right"]),min(choices)[1:])
                    a,b,new = (event[k] for k in ("left","right","new"))
                    active[new] = active.pop(a)+active.pop(b)
                    predicted += event["pairs"]

    def test_projection_excludes_reference_and_derived_keys(self):
        row = project({"<page title>":"Camera","gtId":"gold","famer_model_list":"derived",
                       "srcId":"source","spec_id":"record"}, "dexter")
        self.assertEqual(row["title"],"Camera")
        self.assertEqual(set(row.values()),{"","Camera"})


if __name__ == "__main__":
    unittest.main()

