from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_unique_and_complete_fields():
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(encoding="utf-8"))
    ids = [row["experiment_id"] for row in manifest["experiments"]]
    assert len(ids) == len(set(ids))
    assert set(row["group"] for row in manifest["experiments"]) >= {"E01", "E02", "E03", "E04T4", "E04F6", "E05", "E06", "E07", "E08"}
    assert all(row.get("configuration_hash") for row in manifest["experiments"])


def test_non_llm_oracles_only():
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(encoding="utf-8"))
    assert all(row["oracle_type"] == "perfect" for row in manifest["experiments"])
