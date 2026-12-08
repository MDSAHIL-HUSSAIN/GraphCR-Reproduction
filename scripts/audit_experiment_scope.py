from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "68c0df6c774b2ff08edc9ae2491301deb00cc583"
IMPLEMENTATION_FILES = [
    ROOT / "run_all.py",
    ROOT / "vendor/graphCR/graphCR/evaluation/al_famer.py",
    ROOT / "vendor/graphCR/graphCR/active_learning/classification.py",
    ROOT / "vendor/graphCR/graphCR/active_learning/selection_methods/bootstrap.py",
    ROOT / "vendor/graphCR/graphCR/feature_generation/graph_feature_generation.py",
]


def implementation_hash() -> str:
    digest = hashlib.sha256()
    digest.update(SOURCE_COMMIT.encode())
    for path in IMPLEMENTATION_FILES:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def normalized_method(row: dict) -> str:
    method = str(row.get("baseline_method"))
    return "graphcr" if method.startswith("graphcr_") else method


def scientific_config(row: dict, code_hash: str) -> dict:
    return {
        "dataset": row.get("dataset"),
        "threshold": row.get("threshold"),
        "input_graph": row.get("input_graph"),
        "input_graph_checksum": row.get("input_graph_checksum"),
        "feature_combination": row.get("feature_combination"),
        "feature_ids": row.get("feature_ids"),
        "graph_features": row.get("graph_features"),
        "edge_features": row.get("edge_features"),
        "selection_strategy": row.get("selection_strategy"),
        "initial_training_size": row.get("initial_training_size"),
        "labeling_budget": row.get("labeling_budget"),
        "iteration_budget": row.get("iteration_budget"),
        "bootstrap_classifier_count": row.get("bootstrap_classifier_count"),
        "oracle_type": row.get("oracle_type"),
        "noise_ratio": row.get("noise_ratio"),
        "baseline_method": normalized_method(row),
        "seed": row.get("seed"),
        "source_commit": SOURCE_COMMIT,
        "implementation_hash": code_hash,
    }


def canonical_hash(row: dict, code_hash: str) -> str:
    payload = json.dumps(scientific_config(row, code_hash), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def load_completed_ids() -> set[str]:
    completed: set[str] = set()
    for path in (ROOT / "results/raw").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("execution_status") == "completed" and record.get("experiment_id"):
                completed.add(record["experiment_id"])
    return completed


def main() -> None:
    original_path = ROOT / "configs/experiment_manifest.yaml"
    original = yaml.safe_load(original_path.read_text(encoding="utf-8"))
    code_hash = implementation_hash()
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in original["experiments"]:
        buckets[canonical_hash(row, code_hash)].append(row)

    completed_ids = load_completed_ids()
    audited_rows: list[dict] = []
    duplicate_links: list[dict] = []
    for digest, source_rows in sorted(buckets.items()):
        representative = source_rows[0]
        targets = sorted({(row["group"], row["paper_section"]) for row in source_rows})
        statuses = {row["status"] for row in source_rows}
        status = "pending" if "pending" in statuses else sorted(statuses)[0]
        source_ids = [row["experiment_id"] for row in source_rows]
        completed_sources = sorted(set(source_ids) & completed_ids)
        audited = {
            "experiment_id": f"cfg-{digest[:16]}",
            "canonical_hash": digest,
            **scientific_config(representative, code_hash),
            "repetition": representative.get("repetition"),
            "status": "completed" if completed_sources else status,
            "paper_targets": [{"group": group, "paper_section": paper} for group, paper in targets],
            "source_experiment_ids": source_ids,
            "completed_source_experiment_ids": completed_sources,
            "duplicate_count": len(source_rows) - 1,
            "runtime_profile_required": any(row.get("group") == "E08" for row in source_rows),
            "execution_dependencies": sorted({dep for row in source_rows for dep in row.get("execution_dependencies", [])}),
            "expected_output_artifacts": sorted({artifact for row in source_rows for artifact in row.get("expected_output_artifacts", [])}),
        }
        audited_rows.append(audited)
        if len(source_rows) > 1:
            duplicate_links.append({"canonical_hash": digest, "source_experiment_ids": source_ids, "paper_targets": audited["paper_targets"]})

    blocked_reasons = Counter(row["status"] for row in audited_rows if str(row["status"]).startswith("blocked"))
    group_targets = Counter(target["group"] for row in audited_rows for target in row["paper_targets"])
    summary = {
        "original_rows": len(original["experiments"]),
        "audited_unique_rows": len(audited_rows),
        "duplicates_removed": len(original["experiments"]) - len(audited_rows),
        "unique_executable": sum(row["status"] in {"pending", "completed"} for row in audited_rows),
        "already_completed": sum(row["status"] == "completed" for row in audited_rows),
        "unique_pending": sum(row["status"] == "pending" for row in audited_rows),
        "unique_blocked": sum(str(row["status"]).startswith("blocked") for row in audited_rows),
        "blocked_reasons": dict(blocked_reasons),
        "paper_target_counts": dict(group_targets),
    }
    audited_manifest = {
        "schema_version": 2,
        "generated_from": original_path.relative_to(ROOT).as_posix(),
        "source_commit": SOURCE_COMMIT,
        "implementation_hash": code_hash,
        "canonical_hash_fields": list(scientific_config(original["experiments"][0], code_hash)),
        "summary": summary,
        "experiments": audited_rows,
    }
    target = ROOT / "configs/experiment_manifest_audited.yaml"
    target.write_text(yaml.safe_dump(audited_manifest, sort_keys=False, allow_unicode=False), encoding="utf-8")
    (ROOT / "results/tables/redundancy_map.json").write_text(json.dumps(duplicate_links, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
