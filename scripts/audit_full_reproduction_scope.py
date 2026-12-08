from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def is_expanded_only(canonical: dict) -> bool:
    """True only for Figure 9 datasets that are absent from the published panel."""
    groups = {target["group"] for target in canonical.get("paper_targets", [])}
    return bool(groups) and groups <= {"E07"} and canonical.get("dataset") not in {"musicbrainz", "dexter_c0"}


def completed_shards() -> set[str]:
    completed = set()
    for root in (ROOT / "results" / "local" / "shards", ROOT / "results" / "cloud" / "shards"):
        for path in root.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if record.get("execution_status") == "completed":
                completed.add(path.stem)
    return completed


def main() -> None:
    original = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(encoding="utf-8"))
    audited = yaml.safe_load((ROOT / "configs" / "experiment_manifest_audited.yaml").read_text(encoding="utf-8"))
    assignments = json.loads((ROOT / "configs" / "execution_assignments.json").read_text(encoding="utf-8"))
    progress_path = ROOT / "results" / "cloud" / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    baseline_path = ROOT / "results" / "cloud" / "baseline_progress.json"
    baseline_progress = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    completed = completed_shards()
    manifest_completed = {row["experiment_id"] for row in audited["experiments"] if row["status"] == "completed"}
    running = set(progress.get("running", {})) | set(progress.get("external_running", {})) | set(baseline_progress.get("running", {}))
    source_to_canonical = {}
    representatives = set()
    for row in audited["experiments"]:
        sources = row.get("source_experiment_ids", [])
        if sources:
            representatives.add(sources[0])
        for source in sources:
            source_to_canonical[source] = row

    row_audit = []
    for source in original["experiments"]:
        canonical = source_to_canonical[source["experiment_id"]]
        canonical_id = canonical["experiment_id"]
        duplicate = source["experiment_id"] not in representatives
        method = source.get("baseline_method")
        if duplicate:
            disposition = "scientific_duplicate_reused"
            reason = "Identical canonical hash already represents this cross-section configuration."
        elif canonical_id in completed:
            disposition = "completed_valid_shard"
            reason = "A canonical completed shard exists."
        elif canonical_id in manifest_completed:
            disposition = "completed_preexisting_kaggle"
            reason = "Completed source output was incorporated during canonicalization."
        elif canonical_id in running:
            disposition = "running_cloud"
            reason = "Canonical experiment is active on the cloud worker."
        elif method in {"err_louvain", "err_louvain_sim"}:
            disposition = "queued_official_followup"
            reason = "Official GraphCR baseline module and paper thresholds 0.2/0.3 verified; scheduled after GraphCR."
        elif method == "input_graph":
            disposition = "validated_dataset_support"
            reason = "E01 dataset checks were validated and are materialized as canonical validation shards."
        elif method == "bayesian_signed_rank":
            disposition = "postprocessing_pending_e05"
            reason = "E06 runs only after all reproducible E05 methods finish."
        elif source["status"] == "blocked_missing_methodology":
            disposition = "blocked_unpublished_feature_definition"
            reason = "Feature combinations f05-f08 are not defined in the paper, supplement, public code, or public history."
        elif method == "clip":
            disposition = "blocked_official_code_integration_unverified"
            reason = "Official Apache Flink/Gradoop CLIP code was located, but GraphCR-compatible input adaptation and numerical equivalence are not published or validated."
        elif str(method).startswith("mscd_"):
            disposition = "blocked_no_official_implementation"
            reason = "The papers provide methodology, but no author-released MSCD-AP/HAC implementation was found."
        elif assignments.get(canonical_id) in {"cloud", "cloud_followup_baseline", "cloud_followup_validation"}:
            disposition = "queued_cloud"
            reason = "Canonical experiment is assigned to an autonomous cloud phase."
        else:
            disposition = "pending_unassigned"
            reason = "No verified executable ownership is currently available."
        if is_expanded_only(canonical):
            required_class = "expanded_reproduction_only"
        elif source["group"] == "E01":
            required_class = "paper_supporting_validation"
        elif source["group"] == "E07" and source["dataset"] not in {"musicbrainz", "dexter_c0"}:
            required_class = "expanded_row_reuses_paper_required_canonical"
        else:
            required_class = "paper_result"
        row_audit.append({
            "source_experiment_id": source["experiment_id"], "canonical_experiment_id": canonical_id,
            "group": source["group"], "paper_section": source["paper_section"], "dataset": source["dataset"],
            "baseline_method": method, "original_status": source["status"], "disposition": disposition,
            "paper_required_class": required_class,
            "reason": reason,
        })

    logical_counts = Counter(row["disposition"] for row in row_audit)
    canonical_state = Counter()
    group_state: dict[str, Counter] = defaultdict(Counter)
    for row in audited["experiments"]:
        experiment_id = row["experiment_id"]
        method = row.get("baseline_method")
        if experiment_id in completed:
            state = "completed"
        elif experiment_id in manifest_completed:
            state = "completed_preexisting"
        elif experiment_id in running:
            state = "running"
        elif str(row["status"]).startswith("blocked"):
            state = "blocked"
        elif method == "bayesian_signed_rank":
            state = "postprocessing_pending"
        elif assignments.get(experiment_id) in {"cloud", "cloud_followup_baseline", "cloud_followup_validation"}:
            state = "queued"
        else:
            state = "pending_unassigned"
        canonical_state[state] += 1
        for target in row.get("paper_targets", []):
            group_state[target["group"]][state] += 1

    coverage = {
        "Table 2 / Table 3 / Appendix A": "E01 dataset/linkage validation complete; published summary values mapped.",
        "Figure 4": "E02 GraphCR feature combinations f01-f04 runnable; f05-f08 blocked because definitions are unpublished.",
        "Figure 5": "E03 bootstrap and bootstrap-ext GraphCR configurations scheduled.",
        "Table 4": "Perfect-oracle GraphCR portion scheduled; proprietary LLM oracle values are reference-only.",
        "Figure 6": "Perfect-oracle GraphCR portion scheduled; GPT-3.5 base/fine-tuned arms excluded without released labels/models.",
        "Figure 7": "GraphCR scheduled; official err-louvain variants queued as follow-up; CLIP integration unverified; MSCD implementations unavailable.",
        "Figure 8": "E06 Bayesian decision matrix remains partial until all Figure 7 methods are reproducible.",
        "Figure 9": "E07 noise experiments scheduled for all expanded datasets; paper display focuses on MusicBrainz and Dexter C0.",
        "Table 5": "E08 budget-2000 runtime configurations scheduled for all 13 graphs.",
    }
    paper_required_rows = [row for row in audited["experiments"] if not is_expanded_only(row)]
    expanded_only_rows = [row for row in audited["experiments"] if is_expanded_only(row)]
    paper_required_blocked = sum(str(row["status"]).startswith("blocked") for row in paper_required_rows)
    report = {
        "manifest_reconciliation": {
            "logical_rows": len(original["experiments"]),
            "logical_runnable_original": sum(row["status"] == "pending" for row in original["experiments"]),
            "logical_blocked_original": sum(str(row["status"]).startswith("blocked") for row in original["experiments"]),
            "canonical_unique_rows": len(audited["experiments"]),
            "canonical_executable": audited["summary"]["unique_executable"],
            "canonical_blocked": audited["summary"]["unique_blocked"],
            "paper_required_canonical": len(paper_required_rows),
            "paper_required_executable": len(paper_required_rows) - paper_required_blocked,
            "paper_required_blocked": paper_required_blocked,
            "expanded_reproduction_only_canonical": len(expanded_only_rows),
            "scientific_duplicates_removed": audited["summary"]["duplicates_removed"],
            "current_graphcr_campaign_scope": 1054,
            "difference_1544_minus_1054": {
                "scientific_duplicates": 390,
                "preexisting_kaggle_completed": 8,
                "e01_dataset_validations": 13,
                "err_louvain_followup": 78,
                "e06_postprocessing": 1,
                "total": 490,
            },
        },
        "current_canonical_state": dict(canonical_state),
        "logical_dispositions": dict(logical_counts),
        "blocked_reconciliation": {
            "unpublished_feature_combinations_f05_f08": 468,
            "clip_official_code_found_but_integration_unverified": 39,
            "mscd_no_official_implementation_found": 156,
            "total": 663,
        },
        "proprietary_llm_scope": {
            "status": "excluded_not_enumerated_in_2207",
            "reason": "Prompts are described, but cached labels, exact API snapshots, fine-tuned models, and original stochastic outputs are not released; exact experiment count is not fabricated.",
        },
        "group_state": {key: dict(value) for key, value in sorted(group_state.items())},
        "paper_coverage": coverage,
        "official_evidence": {
            "graphcr": "https://github.com/vicolinho/graphCR",
            "clip": "https://github.com/dbs-leipzig/FAMER_Clustering",
            "mscd_ap_paper": "https://pubs.dbs.uni-leipzig.de/research/publications/extended-affinity-propagation-clustering-for-multi-source-entity-resolution",
            "mscd_hac_paper": "https://www.scitepress.org/Papers/2021/106496/106496.pdf",
        },
        "limitations": [
            "The original three random seeds are unpublished; 31, 41 and 59 are declared deterministic replacements.",
            "WDC was reconstructed from the published linkage protocol and public ALMSER features.",
            "Cross-platform GraphCR numerical differences, including the material MusicBrainz difference, remain documented.",
            "A complete Figure 8 cannot be claimed while CLIP/MSCD rows remain blocked.",
        ],
    }
    audits = ROOT / "results" / "audits"
    audits.mkdir(parents=True, exist_ok=True)
    (audits / "full_scope_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    with (audits / "row_level_scope_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row_audit[0].keys()); writer.writeheader(); writer.writerows(row_audit)

    runtime_path = ROOT / "results" / "benchmarks" / "cloud_remaining_runtime_estimate.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {}
    lines = [
        "# Full GraphCR reproduction coverage audit", "",
        "## Reconciliation", "",
        "- 2,207 logical non-proprietary manifest rows: 1,544 originally runnable and 663 blocked.",
        "- 1,817 canonical unique configurations after removing 390 scientifically identical cross-section duplicates.",
        "- 1,154 canonical executable tasks, including E01 validation, official Louvain baselines and E06 postprocessing.",
        "- 1,628 canonical configurations are paper-required (965 executable and 663 blocked); 189 runnable Figure 9 configurations are expanded-only C50/C100/WDC noise tests.",
        "- The 1,054 campaign scope is GraphCR canonical work not already completed on Kaggle.",
        "- The 490-row difference is exactly 390 duplicates + 8 Kaggle-completed + 13 E01 + 78 Louvain + 1 E06.",
        "", "## Verified execution state", "",
        f"- Completed with valid atomic shards: {canonical_state.get('completed', 0)}.",
        f"- Completed pre-existing Kaggle configurations: {canonical_state.get('completed_preexisting', 0)}.",
        f"- Running: {canonical_state.get('running', 0)}.",
        f"- Queued (GraphCR plus official follow-up): {canonical_state.get('queued', 0)}.",
        f"- Postprocessing pending: {canonical_state.get('postprocessing_pending', 0)}.",
        f"- Blocked: {canonical_state.get('blocked', 0)}.",
        (f"- Refreshed non-blocking estimate: {runtime.get('estimated_remaining_cloud_hours', 0):.2f} hours and "
         f"${runtime.get('estimated_remaining_cost_usd_before_credits_disk_tax', 0):.2f} before credits, disk and tax."),
        "", "## Autonomous completion", "",
        "- `graphcr-cloud.service` chains to `graphcr-paper-followup.service`, then `graphcr-finalize.service`.",
        "- A persistent deadline timer invokes the same finalizer at the authorized deadline.",
        "- The finalizer validates shards/hashes, flushes checkpoints/progress/logs, writes final summaries, and powers off without deleting the VM or disk.",
        "- Dry-run validation found 124 valid completed shards and no validation issues; shutdown was not triggered.",
        "", "## Blocked configurations", "",
        "- 468: unpublished f05-f08 feature definitions; no scientifically defensible execution can be created.",
        "- 39 CLIP: official FAMER code exists, but a GraphCR-compatible adapter/equivalence validation is not published; retained as an integration blocker.",
        "- 156 MSCD-AP/S/C/A-Link: papers and pseudocode exist, but no author-released implementation was found; unofficial substitutes are not used.",
        "", "## Paper coverage", "",
    ]
    lines.extend(f"- {name}: {status}" for name, status in coverage.items())
    lines.extend(["", "## Remaining limitations", ""] + [f"- {item}" for item in report["limitations"]])
    (ROOT / "reports" / "FULL_REPRODUCTION_COVERAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
