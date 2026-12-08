import unittest

from experiment import PROTOCOL, independent_counts, pair_scopes, windows_for
from engine import FEATURES, SharedEvidence, evidence_gate, parse_number, project
import numpy as np


class SharedTests(unittest.TestCase):
    def test_source_projection_drops_benchmark_metadata_and_units_as_ids(self):
        raw = {"Title":"HP 461135-B21 750-GB 10-Pack",
               "Part Number":"461135-B21", "Capacity":"0.75 TB", "Spindle Speed":"7,200 RPM"}
        row, conflicts = project({**raw, "recId":"gold123", "gtId":"gold456", "famer_cluster":"abc42"})
        self.assertEqual((row, conflicts), project(raw))
        self.assertEqual(row.codes[1], "461135b21")
        self.assertEqual(row.measurements[:2], (750., 7200.))
        self.assertEqual(row.pack, 10)
        self.assertFalse({"750gb", "10pack"} & row.title_codes)
        self.assertEqual(project({"Manufacturer Part Number":"750-GB"})[0].codes[1], None)
        self.assertEqual(project({"Part Number":"A123","MPN":"B123"})[1], ["part"])
        self.assertEqual(project({"Part Number":"A-123","MPN":"a123"})[0].codes[1], "a123")

    def test_numeric_slots_preserve_semantics(self):
        self.assertEqual(parse_number("3:35", "duration"), 215)
        self.assertEqual(parse_number("215000 ms", "duration"), 215)
        self.assertEqual(parse_number("02/15", "ordinal"), 2)
        self.assertIsNone(parse_number("2 TB", "duration"))

    def test_support_policy_uses_attributes_and_origin(self):
        x = np.zeros((5, len(FEATURES)), dtype=np.float32)
        x[:, [0, 3, 4]] = .95
        x[:2, FEATURES.index("rare_title_code")] = 1
        x[2, FEATURES.index("duration_agree")] = 1
        x[3:, FEATURES.index("part_agree")] = 1
        x[4, FEATURES.index("pack_conflict")] = 1
        scopes = np.asarray([0, 2, 2, 2, 2])
        self.assertEqual(evidence_gate(x, scopes, PROTOCOL).tolist(), [True, False, True, True, False])

    def test_dataset_name_does_not_affect_retrieval_or_features(self):
        records = [project({"Title": text})[0] for text in
                   ("shared camera a750", "shared camera a750", "standalone camera z340")]
        args = {"filtered":[0, 1, 1], "atom":[0, 1, 2], "discarded":[(0,1)],
                "groups":[["a"],["b"],["c"]], "index":{"a":0,"b":1,"c":2}}
        left = SharedEvidence(records, {**args, "family":"musicbrainz"}, PROTOCOL)
        right = SharedEvidence(records, {**args, "family":"wdc"}, PROTOCOL)
        self.assertEqual(left.discover(True), right.discover(True))
        self.assertTrue(all(args["filtered"][a] != args["filtered"][b] for a,b in left.discover(True)))
        pairs = np.asarray([[0, 1],[1, 2]])
        np.testing.assert_array_equal(left.features(pairs), right.features(pairs))

    def test_expands_a_candidate_to_every_implied_pair(self):
        data = {"index":{"a":0,"b":1,"c":2}, "groups":[["a","b"],["c"]],
                "atom":[0,0,1], "raw":[0,1,0], "discarded":[(0,2)]}
        pairs, keys, windows, skipped = windows_for(data, {(0,2):4}, set())
        self.assertEqual(keys.tolist(), [[0,1]])
        self.assertEqual(pairs.tolist(), [[0,2],[1,2]])
        self.assertEqual(windows.tolist(), [[0,2]])
        self.assertEqual(pair_scopes(data, pairs).tolist(), [0,2])
        self.assertEqual(windows_for(data, {(0,2):4}, {(0,1)})[0].size, 0)
        self.assertEqual(independent_counts(np.array([0,0,1]), np.array([0,1,1])), (0,1,1))


if __name__ == "__main__":
    unittest.main()

