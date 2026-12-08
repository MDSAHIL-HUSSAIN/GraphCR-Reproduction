from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROGRESS = ROOT / "results" / "cloud" / "progress.json"
MANIFEST = ROOT / "configs" / "experiment_manifest_audited.yaml"
ASSIGNMENTS = ROOT / "configs" / "execution_assignments.json"
SUMMARY_JSON = ROOT / "results" / "cloud" / "final_execution_summary.json"
SUMMARY_MD = ROOT / "results" / "cloud" / "FINAL_EXECUTION_SUMMARY.md"
VERIFY_JSON = ROOT / "results" / "cloud" / "shutdown_verification.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def active_count(progress: dict) -> int:
    return len(progress.get("running", {})) + len(progress.get("external_running", {}))


def service_active(name: str) -> bool:
    return subprocess.run(["/usr/bin/systemctl", "is-active", "--quiet", name], check=False).returncode == 0


def baseline_active_count() -> int:
    path = ROOT / "results" / "cloud" / "baseline_progress.json"
    if not path.exists():
        return 0
    return len(read_json(path).get("running", {}))


def validate_shards(progress: dict) -> dict:
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    rows = {row["experiment_id"]: row for row in manifest["experiments"]}
    assignments = read_json(ASSIGNMENTS)
    roots = [ROOT / "results" / "local" / "shards", ROOT / "results" / "cloud" / "shards"]
    valid: dict[str, str] = {}
    issues: list[dict] = []
    for shard_root in roots:
        for path in sorted(shard_root.glob("*.json")):
            try:
                record = read_json(path)
            except Exception as exc:
                issues.append({"path": str(path), "issue": "invalid_json", "detail": str(exc)})
                continue
            experiment_id = record.get("experiment_id", path.stem)
            if record.get("execution_status") != "completed":
                continue
            expected = rows.get(experiment_id)
            if expected is None:
                issues.append({"experiment_id": experiment_id, "path": str(path), "issue": "unknown_experiment"})
                continue
            if record.get("canonical_hash") != expected.get("canonical_hash"):
                issues.append({"experiment_id": experiment_id, "path": str(path), "issue": "canonical_hash_mismatch"})
                continue
            if experiment_id in valid:
                issues.append({"experiment_id": experiment_id, "path": str(path), "issue": "duplicate_completed_shard",
                               "first_path": valid[experiment_id]})
                continue
            valid[experiment_id] = str(path)

    progress_completed = set(progress.get("completed", []))
    missing_progress_shards = sorted(progress_completed - set(valid))
    for experiment_id in missing_progress_shards:
        issues.append({"experiment_id": experiment_id, "issue": "progress_completed_without_valid_shard"})
    cloud_owned = {key for key, value in assignments.items() if value == "cloud"}
    cloud_completed = cloud_owned & set(valid)
    return {
        "valid": not issues,
        "valid_completed_shards": len(valid),
        "valid_cloud_completed_shards": len(cloud_completed),
        "cloud_owned_total": len(cloud_owned),
        "cloud_owned_remaining": len(cloud_owned - cloud_completed),
        "missing_progress_shards": missing_progress_shards,
        "issues": issues,
    }


def build_summary(progress: dict, validation: dict, reason: str, eligible: bool, dry_run: bool) -> dict:
    return {
        "generated_utc": time.time(),
        "reason": reason,
        "dry_run": dry_run,
        "shutdown_eligible": eligible,
        "shutdown_will_execute": eligible and not dry_run and validation["valid"],
        "campaign_status": progress.get("status"),
        "authorized_deadline_utc": progress.get("authorized_deadline_utc"),
        "completed_count": len(progress.get("completed", [])),
        "queued_count": int(progress.get("queued", 0)),
        "active_count": active_count(progress),
        "failed_count": len(progress.get("failed", {})),
        "paper_followup_service_active": service_active("graphcr-paper-followup.service"),
        "baseline_active_count": baseline_active_count(),
        "validation": validation,
        "preservation": {
            "result_disk": "persistent boot disk retained",
            "vm_resource": "instance retained; poweroff only",
            "logs": ["logs/cloud/scheduler.out.log", "logs/cloud/scheduler.err.log", "logs/cloud/experiments/"],
            "progress": str(PROGRESS.relative_to(ROOT)),
        },
    }


def write_summary(summary: dict, target: Path) -> None:
    atomic_write(target, json.dumps(summary, indent=2, sort_keys=True))
    if target == SUMMARY_JSON:
        validation = summary["validation"]
        markdown = f"""# GraphCR final cloud execution summary

- Campaign status: `{summary['campaign_status']}`
- Completion reason: `{summary['reason']}`
- Completed canonical experiments: {summary['completed_count']}
- Queued experiments: {summary['queued_count']}
- Active experiments: {summary['active_count']}
- Failed experiments: {summary['failed_count']}
- Valid completed shards: {validation['valid_completed_shards']}
- Cloud-owned remaining: {validation['cloud_owned_remaining']}
- Shard audit valid: `{validation['valid']}`
- VM action: power off only; instance and persistent disk retained.
"""
        atomic_write(SUMMARY_MD, markdown)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reason", default="manual")
    parser.add_argument("--shutdown", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-drain-minutes", type=float, default=120)
    args = parser.parse_args()

    progress = read_json(PROGRESS)
    now = time.time()
    deadline = float(progress.get("authorized_deadline_utc") or 0)
    successful = (progress.get("status") == "complete" and int(progress.get("queued", 0)) == 0
                  and active_count(progress) == 0 and not progress.get("failed"))
    deadline_reached = bool(deadline and now >= deadline)
    eligible = successful or deadline_reached

    followup_active = service_active("graphcr-paper-followup.service")
    if not args.dry_run and deadline_reached and (active_count(progress) or followup_active or baseline_active_count()):
        (PROGRESS.parent / "STOP_AFTER_CURRENT").touch()
        (PROGRESS.parent / "STOP_AFTER_CURRENT_BASELINE").touch()
        stop_at = time.time() + args.max_drain_minutes * 60
        while time.time() < stop_at:
            time.sleep(15)
            progress = read_json(PROGRESS)
            followup_active = service_active("graphcr-paper-followup.service")
            if active_count(progress) == 0 and not followup_active and baseline_active_count() == 0:
                break
        if active_count(progress) or followup_active or baseline_active_count():
            validation = validate_shards(progress)
            summary = build_summary(progress, validation, "deadline_drain_timeout", False, False)
            write_summary(summary, SUMMARY_JSON)
            os.sync()
            raise SystemExit("Deadline reached, but active experiments did not drain; VM preserved for recovery")

    validation = validate_shards(progress)
    summary = build_summary(progress, validation, args.reason, eligible, args.dry_run)
    write_summary(summary, VERIFY_JSON if args.dry_run else SUMMARY_JSON)
    os.sync()

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    if not eligible:
        print("Campaign is neither successfully complete nor at its authorized deadline; VM remains running")
        return
    if not validation["valid"]:
        raise SystemExit("Completed shard validation failed; VM preserved for investigation")
    if args.shutdown:
        subprocess.run(["/usr/bin/systemctl", "poweroff"], check=True)


if __name__ == "__main__":
    main()
