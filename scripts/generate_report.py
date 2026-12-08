from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "experiment_manifest.yaml").read_text(encoding="utf-8"))
    state_path = ROOT / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"completed": {}, "failed": {}, "running": {}}
    planned = Counter(exp["group"] for exp in manifest["experiments"])
    blocked = Counter(exp["group"] for exp in manifest["experiments"] if exp["status"].startswith("blocked"))
    completed = Counter()
    failed = Counter()
    by_id = {exp["experiment_id"]: exp for exp in manifest["experiments"]}
    for eid in state.get("completed", {}):
        if eid in by_id: completed[by_id[eid]["group"]] += 1
    for eid in state.get("failed", {}):
        if eid in by_id: failed[by_id[eid]["group"]] += 1
    rows = []
    for group in sorted(planned):
        rows.append({"group": group, "planned": planned[group], "completed": completed[group], "failed": failed[group], "blocked": blocked[group], "pending": planned[group] - completed[group] - failed[group] - blocked[group]})
    csv_path = ROOT / "results" / "aggregated" / "coverage.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    table = "\n".join(f"| {r['group']} | {r['planned']} | {r['completed']} | {r['failed']} | {r['blocked']} | {r['pending']} |" for r in rows)
    report = f"""# GraphCR Reproduction Report

## 1. Executive Summary

This report is generated from the experiment manifest and durable run state. It does not claim execution for experiments whose result artifacts are absent.

## 2. Coverage

| Group | Planned | Completed | Failed | Blocked | Pending |
|---|---:|---:|---:|---:|---:|
{table}

## 3. Scientific Scope

The zero-cost baseline uses only the perfect ground-truth oracle. Published GPT-3.5 Turbo, GPT-4, Claude 3 Opus, and proprietary fine-tuning results are reference-only and excluded unless provenance-verifiable cached predictions are found.

## 4. Current Limitations

- Four of eight Section 5.2 feature combinations are not present in the paper, public repository, or its Git history.
- CLIP and MSCD implementations are not included in the public GraphCR repository; their manifest rows remain blocked pending verified original code.
- The WDC graph is independently reconstructed from the paper protocol because the public repository does not provide it.
- Final statistical conclusions and Figures 4-9 remain pending until all applicable executions are validated.
"""
    (ROOT / "reports" / "REPRODUCTION_REPORT.md").write_text(report, encoding="utf-8")
    html_rows = "".join(f"<tr><td>{r['group']}</td><td>{r['planned']}</td><td>{r['completed']}</td><td>{r['failed']}</td><td>{r['blocked']}</td><td>{r['pending']}</td></tr>" for r in rows)
    (ROOT / "reports" / "REPRODUCTION_REPORT.html").write_text(f"<!doctype html><meta charset='utf-8'><title>GraphCR Reproduction</title><style>body{{font:16px system-ui;max-width:1000px;margin:3rem auto;line-height:1.5}}table{{border-collapse:collapse}}th,td{{border:1px solid #bbb;padding:.5rem}}</style><h1>GraphCR Reproduction Report</h1><p>Generated from manifest and durable run state. Missing artifacts are never counted as completed.</p><table><tr><th>Group</th><th>Planned</th><th>Completed</th><th>Failed</th><th>Blocked</th><th>Pending</th></tr>{html_rows}</table>", encoding="utf-8")
    print(json.dumps({"coverage": str(csv_path), "report": str(ROOT / 'reports' / 'REPRODUCTION_REPORT.md')}, indent=2))


if __name__ == "__main__":
    main()
