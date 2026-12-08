import unittest
from types import SimpleNamespace

import numpy as np

from features import documents, edge_cosine, lexical_vectors, serialize


class TextEvidenceTests(unittest.TestCase):
    def test_explicit_fields_exclude_gold_and_record_identifiers(self):
        row = {"Title": " Drive  X\n200 ", "Part Number": " PN-346 ", "gtId": "secret",
               "recId": "also secret", "srcId": "source", "Capacity": "2 TB"}
        self.assertEqual(serialize(row, "wdc"), "title: drive x 200 | part number: pn-346 | capacity: 2 tb")

    def test_documents_reuse_repeated_text_and_preserve_alignment(self):
        entities = {i: SimpleNamespace(properties=p) for i,p in
                    [("b", {"title": "song"}), ("a", {"title": "Song"}), ("c", {"recId": 1})]}
        texts, pos = documents(entities, "musicbrainz")
        self.assertEqual(texts, ["", "title: song"])
        self.assertEqual(pos, {"a": 1, "b": 1, "c": 0})

    def test_sparse_control_is_symmetric_and_handles_missing_text(self):
        matrix = lexical_vectors(["", "title: camera black", "title: camera white"])
        score = edge_cosine(matrix, np.asarray([[0, 1], [1, 2], [2, 1], [2, 2]]))
        self.assertEqual(score[0], 0)
        self.assertAlmostEqual(float(score[1]), float(score[2]), places=6)
        self.assertAlmostEqual(float(score[3]), 1., places=6)

    def test_dense_encoder_score_matches_dot_product(self):
        matrix = np.asarray([[1., 0.], [-.5, np.sqrt(.75)], [0., 0.]], dtype=np.float32)
        np.testing.assert_allclose(edge_cosine(matrix, np.asarray([[0, 1], [1, 0], [0, 2]])),
                                   [-.5, -.5, 0.])


if __name__ == "__main__":
    unittest.main()
