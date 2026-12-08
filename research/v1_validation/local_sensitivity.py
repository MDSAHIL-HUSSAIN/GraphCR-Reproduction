"""Autonomous Windows sensitivity campaign using only exact archived downstream evidence."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import psutil

from . import sensitivity
from .ablation_inputs import independent_metrics, jobs, load_gold
from .publish import publish
from .schedule import save, THREAD_VARIABLES


def worker(ident, out, names):
    for name in names:
        sensitivity.run(ident, name, out, None)


def campaign(out, commit):
    plan = sensitivity.protocol()
    ids = [ident for ident, job in jobs().items() if job["config"]["seed"] in (41, 59, 71)]
    families = plan["family_selection"]["fallback_if_exact_development_unavailable"]
    names = [name for name, (family, _) in sensitivity.variants(plan).items() if family["id"] in families]
    expected = {(ident, name) for ident in ids for name in names}
    progress = out / "progress.json"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0")
    env.update(dict.fromkeys(THREAD_VARIABLES, "1"))

    def run_job(ident):
        while psutil.virtual_memory().available < 2 * 2 ** 30:
            time.sleep(3)
        with (logs / f"{ident}.log").open("a", encoding="utf-8") as stream:
            return subprocess.run([sys.executable, "-B", "-m", __spec__.name, "worker",
                                   ident, str(out), *names], env=env, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode

    save(progress, {"state": "running", "complete": 0, "planned": 156, "failed": []})
    from concurrent.futures import as_completed
    failed = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(run_job, ident): ident for ident in ids}
        for task in as_completed(tasks):
            if task.result():
                failed.append(tasks[task])
            save(progress, {"state": "running", "complete": len(list((out / "trials").rglob("result.json"))),
                            "planned": len(expected), "failed": failed})

    rows = sensitivity.available(out)
    found = {(row["graph_id"], row["variant"]) for row in rows}
    if found - expected:
        raise ValueError("Unexpected sensitivity variants in result directory")
    gold_cache = {}
    for row in rows:
        ident, name = row["graph_id"], row["variant"]
        graph = ident.rsplit("_", 1)[0]
        if graph not in gold_cache:
            gold_cache[graph] = load_gold(jobs()[ident])
        with gzip.open(out / "trials" / ident / name / "partition.json.gz", "rt", encoding="utf-8") as stream:
            recounted = independent_metrics(__import__("json").load(stream), gold_cache[graph])
        if recounted != row["metrics"] or row["unique_oracle_labels"] != 2000 or row["refinement_oracle_queries"] != 0:
            raise ValueError(f"Independent audit failed for {ident}/{name}")
    sensitivity.summarize(out)
    reports = out / "reports"
    reports.mkdir(exist_ok=True)
    stem = "V1_HYPERPARAMETER_SENSITIVITY"
    (reports / f"{stem}.csv").write_bytes((out / "sensitivity.csv").read_bytes())
    summary = ["# V1 hyperparameter sensitivity", "",
               f"Independently rescored {len(rows)}/{len(expected)} frozen-input trials. "
               "These are prespecified stress tests on seeds 41, 59 and 71 with no additional oracle queries.",
               "", "| Variant | n | Mean F1 | Precision | Recall | Worst F1 change (pp) | Median refinement (s) |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        group = [row for row in rows if row["variant"] == name]
        if group:
            values = [100 * mean(r["metrics"][key] for r in group) for key in ("f1", "precision", "recall")]
            worst = min(r["delta_vs_frozen_robust_pp"] for r in group)
            seconds = median(r["refinement_wall_seconds_with_observer"] for r in group)
            summary.append(f"| {name} | {len(group)} | {values[0]:.4f}% | {values[1]:.4f}% | "
                           f"{values[2]:.4f}% | {worst:+.4f} | {seconds:.3f} |")
    summary += ["", "Configurations share corpora. Frozen V1 settings were not updated.",
                "WDC uses a reconstructed graph with upstream supervision and gold-conditioned eligibility.", ""]
    (reports / f"{stem}.md").write_text("\n".join(summary), encoding="utf-8")
    save(reports / f"{stem}.json", {"commit": commit, "rows": rows, "expected": len(expected),
                                   "failed_workers": failed, "missing": sorted(expected - found)})
    save(reports / "sensitivity_audit.json", {"independently_rescored": len(rows), "additional_queries": 0,
                                              "missing": sorted(expected - found), "commit": commit})
    base_status = Path("RESEARCH_STATUS.md").read_text(encoding="utf-8")
    (reports / "RESEARCH_STATUS.md").write_text(base_status + "\n## Sensitivity results\n\n"
        f"Audited {len(rows)} of {len(expected)} frozen-input trials. "
        "See [sensitivity results](research/reports/V1_HYPERPARAMETER_SENSITIVITY.md).\n", encoding="utf-8")
    save(progress, {"state": "validated", "complete": len(rows), "planned": len(expected), "failed": failed})
    publish(commit, "results/v1-sensitivity", reports)
    save(progress, {"state": "published", "complete": len(rows), "planned": len(expected), "failed": failed})
    return int(found != expected)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    else:
        raise SystemExit(campaign(Path(sys.argv[1]).resolve(), sys.argv[2]))
