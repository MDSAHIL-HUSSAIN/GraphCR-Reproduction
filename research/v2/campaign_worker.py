"""Execute one immutable graph/seed job in the staged campaign."""
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import run
import repeated
from evaluate import audit_arm, diagnostics, gold_for
from inputs import file_hash, jobs
from recovery import ARMS, recover


def evaluate_cached(job, data, candidates, bank, vetoes, meta, folder, expected, truth, diag):
    for arm in ARMS:
        if run.valid_arm(folder, arm, expected, meta["evidence_sha256"]):
            continue
        start = perf_counter()
        decisions = folder/f"{arm}.decisions.jsonl.gz"
        with run.atomic_file(decisions) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            atoms, history, counts = recover([len(g) for g in data["groups"]], bank, vetoes, arm,
                                              run.CONFIG_DATA, lambda row: stream.write(json.dumps(row)+"\n"))
        final = [sorted(u for i in group for u in data["groups"][i]) for group in atoms]
        partition = folder/f"{arm}.partition.json.gz"
        with run.atomic_file(partition) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump({"partition": final, "merge_checkpoint": history}, stream)
        seconds = perf_counter()-start
        audit = audit_arm(data, final, history, truth, diag, bank)
        audit_path = folder/f"{arm}.merge_audit.json"
        run.save(audit_path, history)
        run.save(folder/f"{arm}.json", dict(arm=arm, id=job["id"], dataset=job["dataset"],
                 seed=job["config"]["seed"], threshold=job["threshold"], identity=expected,
                 evidence_sha256=meta["evidence_sha256"],
                 files={x.name:file_hash(x) for x in (partition, decisions, audit_path)}, **audit,
                 baseline=diag["baseline"], candidate_recall=diag["retrieval_recall"],
                 accessible_matches=diag["verified_fragment_tp"], rejection_reasons=counts,
                 seconds=seconds, peak_ram_bytes=run.process_peak(), oracle_queries=0,
                 ledger_size=meta["verifier"]["labels"]))


def main(id, root):
    seed = int(id.rsplit("_", 1)[1])
    job = next(j for j in (jobs() if seed == 31 else repeated.manifest()) if j["id"] == id)
    folder = root/id
    if seed == 31:
        expected = run.identity(job)
        data = run.load_input(job)
    else:
        expected = dict(job=job["config_hash"], graph=job["input_graph_checksum"],
                        frozen_artifact=repeated.registered(job), implementation=run.code_hash(),
                        repeated_adapter=file_hash(Path(repeated.__file__)), config=run.CONFIG_DATA)
        data = repeated.load(job)
    if (folder/"cache.json").exists():
        candidates, bank, vetoes, meta = run.load_cache(folder, expected, data)
    elif seed != 31:
        candidates, bank, vetoes, meta = run.build_cache(job, data, folder, expected)
    else:
        raise ValueError("Preflight evidence is required")
    truth = gold_for(job)
    diag = diagnostics(data, truth, candidates, bank, vetoes, run.CONFIG_DATA)
    run.save(folder/"candidate_diagnostics.json", diag)
    evaluate_cached(job, data, candidates, bank, vetoes, meta, folder, expected, truth, diag)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())

