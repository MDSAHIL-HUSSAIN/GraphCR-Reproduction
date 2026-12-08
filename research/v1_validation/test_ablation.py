"""Small regression cases for frozen-bank V1 replay and matched controls."""

from types import SimpleNamespace
import unittest

import numpy as np

import ablation
from ablation_inputs import independent_metrics
from partition_refinement import DEFAULT_MODELS, Region


def fixture():
    region = Region(("a", "b"), (0, 1), ((0, 1, .55),), ())
    data = SimpleNamespace(
        regions=(region,), partitions={"graphcr": [["a"], ["b"]]},
        job={"config": {
            "models": [vars(m) for m in DEFAULT_MODELS], "seed": 41, "draws": 3,
            "exact_limit": 5, "minimum_gain": 1e-6, "sweeps": 2,
        }},
    )
    parts = ((0, 0), (0, 1))
    # Only the central and optimistic models prefer the merge. The pessimistic
    # model still sees one possible positive, giving a positive F1 gain yet a
    # negative pairwise-accuracy gain from that isolated merge.
    draws = np.asarray([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    weights = np.asarray([[.3, .7], [.6, .4], [.9, .1]])
    return data, {"a": ablation.Bank(parts, weights, draws)}


def check_a3():
    data, banks = fixture()
    v1, _, _ = ablation.replay(data, banks, "A1")
    disagree, _, _ = ablation.replay(data, banks, "A3")
    assert v1 == [["a", "b"]]
    assert disagree == [["a"], ["b"]]


def check_a5():
    data, banks = fixture()
    bank = banks["a"]
    # Worst model is now never positive. The other two models still support F1 gain.
    bank.draws[0] = 1
    frozen, _, _ = ablation.replay(data, banks, "A1")
    relaxed, edits, _ = ablation.replay(data, banks, "A5")
    assert frozen == [["a"], ["b"]]
    assert relaxed == [["a", "b"]]
    assert min(edits[0]["model_gains"]) == 0
    summary = ablation.audit_events(data, edits, {"a": "z", "b": "z"})
    assert summary["beneficial_edits"] == 1
    assert summary["audited_final_tp"] == 1


def check_a4():
    region = Region(tuple("abcde"), (0, 0, 0, 1, 2),
                    ((0, 1, .8), (1, 2, .4), (1, 3, .9), (3, 4, .9)),
                    ((0, 1, 1), (2, 3, 0)))
    for limit in (1, 2, 7):
        bank = ablation.constrained_local_bank(region, DEFAULT_MODELS[1], limit)
        assert 1 <= len(bank) <= limit
        assert all(p[0] == p[1] and p[2] != p[3] for p in bank)


def check_a6():
    _, banks = fixture()
    choice = [(Region((u, v), (0, 1), (), ()), banks["a"]) for u, v in (
        ("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")
    )]
    selected = ablation.random_screen(choice, choice[:2], seed=41)
    assert len(selected) == 2
    assert ablation.random_screen(list(reversed(choice)), choice[:2], seed=41) == selected
    assert sum(len(bank.partitions) for _, bank in selected) == 4


class AblationTests(unittest.TestCase):
    def test_a3_uses_expected_pair_accuracy(self):
        check_a3()

    def test_a4_preserves_constraints_and_limit(self):
        check_a4()

    def test_a5_changes_acceptance_with_same_ranking(self):
        check_a5()

    def test_a6_preserves_count_and_candidate_slots(self):
        check_a6()

    def test_independent_audit_rejects_duplicate_membership(self):
        with self.assertRaisesRegex(ValueError, "duplicate cluster membership"):
            independent_metrics([["a"], ["a", "b"]], {"a": "x", "b": "y"})


if __name__ == "__main__":
    unittest.main()
