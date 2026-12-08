from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prepare import PROTOCOL, Record, candidate_edges, pair_ceiling, read_records
from run import audit_oracle, independent_metrics


class BenchmarkValidation(unittest.TestCase):
    def test_cora_parser_ignores_free_text_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "CORA.xml").write_text(
                '<CORA><NEWREFERENCE id="1">SAME_GOLD_KEY<title>Papers on graphs</title>'
                '</NEWREFERENCE><NEWREFERENCE id="2">SAME_GOLD_KEY<author>Lee Sho</author>'
                '</NEWREFERENCE></CORA>',
                encoding="utf-8",
            )
            with patch.dict(PROTOCOL["datasets"]["cora"], {"record_count": 2}):
                records = read_records("cora", folder)
            self.assertEqual({r.text for r in records}, {"papers on graphs", "lee sho"})
            self.assertEqual({r.source for r in records}, {"cora"})

    def test_graph_considers_only_correct_source_scope(self):
        records = [
            Record("a", "museum", "new york", (40.7, -74.0)),
            Record("b", "atlas", "new york", (40.7, -74.0)),
            Record("c", "museum", "new york", (40.7, -74.0)),
        ]
        self.assertEqual(dict(candidate_edges(records, "settlements")), {(0, 1): 1.0, (1, 2): 1.0})
        self.assertEqual(set(dict(candidate_edges(records, "cora"))), {(0, 1), (0, 2), (1, 2)})
        self.assertEqual(candidate_edges(records, "cora", block_size=1), candidate_edges(records, "cora"))

    def test_independent_metric_class_stratification(self):
        gold = {"a": 1, "b": 1, "c": 2, "d": 2, "e": 3}
        groups = [["a", "b", "c"], ["d"], ["e"]]
        score = independent_metrics(groups, gold)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 2, 1))
        self.assertAlmostEqual(score["f1"], 0.4)
        self.assertEqual(score["pairs_by_predicted_cluster_size"]["3-4"], Counter(tp=1, fp=2))
        ceiling = pair_ceiling(groups, gold)
        self.assertEqual(ceiling["accessible_gold_pairs"], 1)
        self.assertAlmostEqual(ceiling["recall_ceiling"], 0.5)
        with self.assertRaises(ValueError):
            independent_metrics([["a", "b"], ["b", "c", "d", "e"]], gold)

    def test_audit_measures_unique_labels_and_cached_calls(self):
        gold = {"a": 1, "b": 1, "c": 2}
        ledger = {
            "unique_answers": [["a", "b", 1]],
            "calls": [["initial", "b", "a", 1, False], ["active", "a", "b", 1, True]],
        }
        counters = audit_oracle(ledger, gold, 1)
        self.assertEqual(counters["unique_labels"], 1)
        self.assertEqual(counters["calls"], 2)
        ledger["calls"].append(["refinement", "a", "b", 1, True])
        with self.assertRaises(ValueError):
            audit_oracle(ledger, gold, 1)


if __name__ == "__main__":
    unittest.main()
