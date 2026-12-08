"""Recheck all durable result receipts and publish a final or partial CPAL audit."""
import sys
from pathlib import Path

from cloud_campaign import summarize
from cloud_worker import baseline, graph_directory, independent_metrics, result
from experiment import ROOT, load, save
from run_confirmation import load_gzip
from reports.audit_partition_refinement import dataset_files

refs, out = map(Path, sys.argv[1:3])
manifest = load(refs/"manifest.json")
rows, failures, audit = [], {}, {}
gold_by_graph = {}
for entry in manifest["jobs"]:
    job_id = entry["id"]
    try:
        ref = baseline(refs, manifest, job_id)
        row = result(out, ref)
        if row is None:
            continue
        job = ref["job"]
        folder = out/job_id
        for arm, path in (("graphcr_cpal", folder/"learning/incumbent.json.gz"),
                          ("graphcr_cpal_v1", folder/"final/partition.json.gz")):
            graph = job["input_graph"]
            if graph not in gold_by_graph:
                gold_by_graph[graph], *_ = dataset_files(graph_directory(job, refs), job["config"]["seed"])
            if independent_metrics(load_gzip(path), gold_by_graph[graph]) != row["metrics"][arm]:
                raise ValueError(f"Independent final metric mismatch: {arm}")
        oracle = load_gzip(folder/"learning/oracle.json.gz")
        seen = {tuple(pair[:2]) for pair in oracle["unique_answers"]}
        if len(seen) != 2000 or len(oracle["unique_answers"]) != 2000:
            raise ValueError("Frozen oracle budget mismatch")
        rows.append(row)
        audit[job_id] = {"records":row["records"], "total_oracle_calls":len(oracle["calls"]),
                         "cached_oracle_calls":sum(call[-1] for call in oracle["calls"]),
                         "unique_oracle_answers":len(seen)}
    except Exception as exc:
        failures[job_id] = str(exc)
complete = len(rows) == 52 and not failures
save(out/"scientific_report.json", dict(status="complete" if complete else "partial",
                                        audit_failures=failures, audit=audit, **summarize(rows)))
print(f"Independently validated {len(rows)} of 52 jobs; audit failures: {len(failures)}")
raise SystemExit(0 if complete else 1)

