import itertools
import unittest

from verification import discover, pair, verify


class Graph:
    def edges(self, data):
        return [(u, v, {"sim": s}) for u, v, s in [
            ("a", "b", .99), ("a", "c", .90), ("b", "c", .91), ("b", "d", .91)]]


def predicted_pairs(groups):
    return {pair(u, v) for group in groups for u, v in itertools.combinations(group, 2)}


class VerificationTests(unittest.TestCase):
    def test_static_bank_is_cross_filtered_deduplicated_and_deterministic(self):
        self.assertEqual(discover([Graph()], dict(a=0, b=0, c=1, d=1), [("a", "b"), ("c", "d")]),
                         [(.91, "b", "c")])

    def test_four_pair_exposure_can_be_proved_in_three_queries(self):
        before = [("a", "b"), ("c", "d")]
        after, ledger, trace = verify(before, [(1, "a", "c")], {}, lambda *_: 1, 3, 20)
        self.assertEqual(after, [("a", "b", "c", "d")])
        self.assertEqual(len(ledger), 3)
        self.assertEqual(trace[0]["exposure"], 4)

    def test_one_positive_cannot_merge_an_impure_cluster(self):
        before = [("a", "b"), ("c",)]
        after, ledger, trace = verify(before, [(1, "a", "c")], {},
                                      lambda x, y: (x, y) == ("a", "c"), 2, 20)
        self.assertEqual(after, before)
        self.assertEqual(ledger, [["a", "c", 1], ["b", "c", 0]])
        self.assertEqual(trace[0]["outcome"], "queried_nonmatch")

    def test_conflict_blocks_indirect_join(self):
        before = [("a",), ("b",), ("c",)]
        after, ledger, trace = verify(before, [(1, "a", "b"), (.9, "b", "c")], {("a", "c"): 0},
                                      lambda *_: 1, 2, 20)
        self.assertEqual(after, [("a", "b"), ("c",)])
        self.assertEqual(ledger, [["a", "b", 1]])
        self.assertEqual(trace[-1]["outcome"], "known_nonmatch")

    def test_query_limit_and_no_cost_proofs_after_exhaustion(self):
        before = [("a", "b"), ("c",), ("d",), ("e",), ("f",)]
        after, ledger, trace = verify(before, [(1, "a", "c"), (.9, "c", "d"), (.8, "e", "f")],
                                      {("e", "f"): 1}, lambda *_: 1, 1, 1)
        self.assertEqual(after, [("a", "b"), ("c", "d"), ("e", "f")])
        self.assertEqual([e["outcome"] for e in trace], ["join_query_limit", "accepted", "accepted"])
        self.assertEqual(len(ledger), 1)

    def test_added_pairs_are_true_for_every_three_class_assignment(self):
        before = [("a", "b"), ("c",), ("d",), ("e", "f")]
        bank = [(1, u, v) for left, right in itertools.combinations(before, 2) for u in left for v in right]
        initial = predicted_pairs(before)
        for assignment in itertools.product(range(3), repeat=6):
            gold = dict(zip("abcdef", assignment))

            def ask(u, v):
                return int(gold[u] == gold[v])

            seed = {("a", "b"): ask("a", "b"), ("b", "c"): ask("b", "c")}
            after, ledger, trace = verify(before, bank, seed, ask, 4, 3)
            added = predicted_pairs(after) - initial
            self.assertTrue(initial <= predicted_pairs(after))
            self.assertTrue(all(ask(u, v) for u, v in added))
            self.assertLessEqual(len(ledger), 4)
            self.assertEqual(len(ledger), len({tuple(row[:2]) for row in ledger}))
            self.assertEqual(len(added), sum(e["exposure"] for e in trace if e["outcome"] == "accepted"))


if __name__ == "__main__":
    unittest.main()
