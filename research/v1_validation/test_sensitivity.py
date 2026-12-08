"""Regression checks for sensitivity manifests and audit arithmetic."""

from collections import Counter

from unittest import TestCase

from .ablation_inputs import jobs, same_groups
from .sensitivity import audit_operations, choose, options, protocol, trials, variants
from partition_refinement import Region


def test_nominal_manifest_and_prespecified_fallback_counts():
    plan = protocol()
    all_jobs = jobs()
    dev = list(trials(plan, all_jobs))
    assert len(dev) == plan["expected_development_trials"] == 208
    assert {row["seed"] for row in dev} == {31}
    with TestCase().assertRaisesRegex(ValueError, "have 0"):
        choose(plan, dev, [], False)
    decision = choose(plan, dev, [], True)
    assert decision["families"] == ["exact_limit", "model_strength"]
    repeat = [row for row in trials(plan, all_jobs, decision["families"]) if row["seed"] != 31]
    assert len(repeat) == plan["expected_repeat_trials"] == 156
    assert Counter(row["seed"] for row in repeat) == {41: 52, 59: 52, 71: 52}


def test_prespecified_overlays_touch_only_the_named_axis():
    frozen = jobs()["wdc_-1_41"]["config"]
    for variant, (family, level) in variants(protocol()).items():
        diagnostics = options(variant)
        for option, value in diagnostics.items():
            if option == "models":
                for before, model in zip(frozen["models"], value):
                    for key, expected in before.items():
                        if family["operator"] == "add_to_model" and key == family["target"]:
                            expected += level
                        if family["operator"] == "scale_model" and key == family["target"]:
                            expected *= level
                        assert getattr(model, key) == expected
            else:
                assert value == (level if family["target"] == option else frozen[option])


def test_operation_audit_tracks_global_counts_and_constraints():
    regions = (
        Region(("a", "b", "c"), (0, 1, 1), (), ((1, 2, 0),)),
        Region(("d",), (0,), (), ()),
    )
    gold = {"a": "e", "b": "e", "c": "f", "d": "g"}
    original = {"tp": 0, "fp": 1, "fn": 1}
    trace = (("a", 1, (0, 1, 1), (0, 0, 1)),)
    result = audit_operations(regions, trace, [("a", "b"), ("c",), ("d",)], gold, original, same_groups)
    assert result == {"beneficial": 1, "neutral": 0, "harmful": 0, "final_tp": 1,
                      "final_predicted": 1, "inherited_oracle_disagreements": 0,
                      "introduced_oracle_disagreements": 0}
    with TestCase().assertRaisesRegex(ValueError, "trace disagrees"):
        audit_operations(regions, trace, [("a", "b", "c"), ("d",)], gold, original, same_groups)


if __name__ == "__main__":
    test_nominal_manifest_and_prespecified_fallback_counts()
    test_prespecified_overlays_touch_only_the_named_axis()
    test_operation_audit_tracks_global_counts_and_constraints()
    print("3 sensitivity tests passed.")
