from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "experiment_manifest_audited.yaml"
SHARDS = ROOT / "results" / "local" / "shards"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
by_id = {row["experiment_id"]: row for row in manifest["experiments"]}
issues: list[dict] = []
valid: list[str] = []
statuses = Counter()
for path in sorted(SHARDS.glob("*.json")):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append({"file": str(path), "issue": "invalid_json", "error": str(exc)})
        continue
    experiment_id = record.get("experiment_id")
    statuses[record.get("execution_status", "missing")] += 1
    expected = by_id.get(experiment_id)
    if expected is None:
        issues.append({"file": str(path), "issue": "unknown_experiment_id", "experiment_id": experiment_id})
        continue
    comparisons = {
        "canonical_hash": expected.get("canonical_hash"),
        "seed": expected.get("seed"),
        "input_graph_checksum": expected.get("input_graph_checksum"),
        "labeling_budget": expected.get("labeling_budget"),
        "bootstrap_classifier_count": expected.get("bootstrap_classifier_count"),
    }
    mismatches = {key: {"expected": value, "actual": record.get(key)}
                  for key, value in comparisons.items() if record.get(key) != value}
    if record.get("execution_status") != "completed":
        issues.append({"file": str(path), "issue": "not_completed", "experiment_id": experiment_id,
                       "status": record.get("execution_status")})
    elif mismatches:
        issues.append({"file": str(path), "issue": "metadata_mismatch", "experiment_id": experiment_id,
                       "mismatches": mismatches})
    else:
        valid.append(experiment_id)

progress_path = ROOT / "results" / "local" / "progress.json"
progress = json.loads(progress_path.read_text(encoding="utf-8"))
progress_completed = set(progress.get("completed", []))
valid_set = set(valid)
if progress_completed != valid_set:
    issues.append({"issue": "progress_shard_disagreement",
                   "progress_only": sorted(progress_completed - valid_set),
                   "shards_only": sorted(valid_set - progress_completed)})

kaggle_records = []
for path in (ROOT / "results" / "raw").glob("*.jsonl"):
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except Exception as exc:
            issues.append({"file": str(path), "line": line_number, "issue": "invalid_jsonl", "error": str(exc)})
            continue
        if record.get("execution_status") == "completed":
            kaggle_records.append(record)

pending_graphcr = [row for row in manifest["experiments"]
                   if row["status"] == "pending" and row.get("baseline_method") == "graphcr"
                   and row["experiment_id"] not in valid_set]
report = {
    "created_utc": time.time(),
    "manifest": str(MANIFEST),
    "manifest_sha256": sha256(MANIFEST),
    "manifest_summary": manifest.get("summary"),
    "local_shard_files": len(list(SHARDS.glob("*.json"))),
    "local_status_counts": dict(statuses),
    "valid_completed_local": len(valid),
    "valid_completed_local_ids": sorted(valid),
    "completed_jsonl_records": len(kaggle_records),
    "remaining_pending_graphcr": len(pending_graphcr),
    "issues": issues,
    "valid": not issues,
    "progress_status": progress.get("status"),
    "progress_running_count": len(progress.get("running", {})),
}
destination = ROOT / "results" / "audits" / "pre_cloud_migration_audit.json"
destination.parent.mkdir(parents=True, exist_ok=True)
temporary = destination.with_suffix(".json.tmp")
temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
temporary.replace(destination)
print(json.dumps({key: report[key] for key in ["valid", "valid_completed_local", "completed_jsonl_records",
                                                "remaining_pending_graphcr", "progress_status",
                                                "progress_running_count", "issues"]}, indent=2))
if issues:
    raise SystemExit(1)

