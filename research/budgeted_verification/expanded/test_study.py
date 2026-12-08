"""Check score-independent merge ceilings and leakage-resistant schema projection."""
import unittest

from study import bounds, describe, replay
from retrieval import project
from verification import index_partition
from run import checked_metrics


class CandidateTests(unittest.TestCase):
    def test_project_uses_schema_and_normalizes_case(self):
        actual = project({"Part Number": " ABC-123 ", "gtId": "entity", "Capacity": "2 TB"},
                         {"model": ("part number",), "numeric": ("capacity",)})
        self.assertEqual(actual, {"model": ("abc 123",), "numeric": ("2 tb",)})

    def test_true_seed_pair_can_point_to_a_contaminated_join(self):
        partition = [(0, 1), (2,), (3,), (4,)]
        labels = {0: "a", 1: "b", 2: "a", 3: "a", 4: "a"}
        bank = {(0, 2): 4, (2, 3): 1, (3, 4): 1}
        raw = [0, 0, 0, 1, 1]
        owner = index_partition(partition, labels)
        result, caps = describe(bank, partition, owner, labels, raw, checked_metrics(partition, labels))
        self.assertEqual(result["true_candidate_record_pairs"], 3)
        self.assertEqual(result["contaminated_joins"], 1)
        self.assertEqual(result["correct_joins"], 2)
        self.assertEqual(result["pure_connected_pair_ceiling"], 3)
        self.assertEqual(result["arbitrary_connected_pair_ceiling"], 6)
        caps_at_budget = bounds(caps, partition, owner, labels, {})
        self.assertEqual(caps_at_budget[25], 3)
        curve = replay(partition, [(1., 2, 3), (.8, 3, 4)], {}, labels, 2, keep_trace=True)
        self.assertEqual(curve["true_pairs_recovered"], 3)
        self.assertEqual(curve["queries"], 2)
        self.assertEqual(curve["new_false_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
