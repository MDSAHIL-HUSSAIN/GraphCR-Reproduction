"""Campaign gates, independent membership validation and research summaries."""
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json
from statistics import mean, stdev

import numpy as np

import run
from evaluate import gold_for
from inputs import ROOT, file_hash, jobs, read_json
from recovery import ARMS


def score_diagnostics(path, truth):
    with np.load(path, allow_pickle=False) as f:
        ids = f["record_ids"].tolist()
        owner = f["fragment_owner"]
        source_candidates = f["candidates"]
        raw = f["raw_component"]
        pairs = f["pairs"]
        truth_array = np.asarray([truth[uid] for uid in ids])
        hits = truth_array[pairs[:, 0]] == truth_array[pairs[:, 1]]
        cum = np.append(0, np.cumsum(hits, dtype=np.int64))
        source_hits = defaultdict(Counter)
        flags = defaultdict(int)
        for a, b, mask in source_candidates:
            x, y = sorted((int(owner[a]), int(owner[b])))
            flags[x, y] |= int(mask)
            scope = "disconnected_raw" if raw[a] != raw[b] else "discarded_scope"
            for name in (f"channels_{mask}", scope):
                source_hits[name]["proposed"] += 1
                source_hits[name]["true"] += int(truth_array[a] == truth_array[b])
        bins = defaultdict(Counter)
        for edge, (lo, hi), q in zip(f["fragment_pairs"], f["fragment_windows"],
                                     f["fragment_consistency"]):
            bucket = min(int(10*q), 9)
            source = flags[tuple(edge)]
            for key in (f"score_{bucket}", f"atomic_channels_{source}"):
                bins[key]["implied"] += int(hi-lo)
                bins[key]["true"] += int(cum[hi]-cum[lo])
    return {k: dict(v) for k, v in sorted((source_hits | bins).items())}


def feasibility(out):
    rows = []
    for job in jobs():
        folder = out/job["id"]
        row = read_json(folder/"feasibility.json")
        if row["identity"] != run.identity(job):
            raise ValueError("Stale feasibility report")
        if file_hash(folder/"evidence.npz") != row["cache"]["evidence_sha256"]:
            raise ValueError("Invalid evidence cache digest")
        row["score_and_source_audit"] = score_diagnostics(folder/"evidence.npz", gold_for(job))
        rows.append(row)
    config = run.CONFIG_DATA
    ceiling_pp = mean(100*(r["verified_gate_f1_ceiling"]-r["baseline"]["v1"]["f1"]) for r in rows)
    macro_precision = mean(r["eligible_pool_pair_precision"] for r in rows)
    macro_cv_lift = mean(r["cache"]["verifier"]["cv_ap_lift"] or 0.0 for r in rows)
    passed = (ceiling_pp >= config["min_feasible_mean_gain_pp"]
              and macro_precision >= config["min_candidate_pair_precision"]
              and macro_cv_lift >= config["min_ledger_cv_ap_lift"])
    summary = dict(passed=passed, rows=rows, mean_per_graph_feasible_ceiling_pp=ceiling_pp,
                   mean_eligible_pool_pair_precision=macro_precision, mean_ledger_cv_ap_lift=macro_cv_lift,
                   implementation=run.code_hash(), config=config,
                   total_cache_bytes=sum((out/r["id"]/"evidence.npz").stat().st_size for r in rows),
                   worker_seconds=sum(r["seconds"] for r in rows),
                   peak_worker_bytes=max(r["peak_ram_bytes"] for r in rows))
    run.save(out/"feasibility_summary.json", summary)
    return summary


def pair_set(groups):
    return {tuple(sorted(p)) for group in groups for p in combinations(group, 2)}


def independent(row, job, folder, truth, truth_pairs):
    with gzip.open(folder/f"{row['arm']}.partition.json.gz", "rt", encoding="utf-8") as stream:
        partition = json.load(stream)["partition"]
    ids = [u for group in partition for u in group]
    if len(ids) != len(truth) or set(ids) != set(truth):
        raise ValueError(f"Coverage failure: {row['id']}")
    actual = pair_set(partition)
    tp = len(actual & truth_pairs)
    pred, total = len(actual), len(truth_pairs)
    recalculated = dict(tp=tp, fp=pred-tp, fn=total-tp, precision=tp/pred if pred else 0.0,
                        recall=tp/total if total else 0.0, f1=2*tp/(pred+total) if pred+total else 0.0)
    if (recalculated != {k:row[k] for k in recalculated} or row["ledger_size"] != 2000
            or row["oracle_queries"] != 0 or row["identity"]["job"] != job["config_hash"]):
        raise ValueError(f"Saved result audit mismatch: {row['id']}")


def audit_jobs(out, requested, partial=False):
    rows = []
    for job in requested:
        folder = out/job["id"]
        found = [arm for arm in ARMS if (folder/f"{arm}.json").exists()]
        if not found and partial:
            continue
        if len(found) != len(ARMS) and not partial:
            raise ValueError(f"Incomplete graph: {job['id']}")
        meta = read_json(folder/"cache.json")
        if (meta["identity"]["graph"] != job["input_graph_checksum"]
                or file_hash(folder/"evidence.npz") != meta["evidence_sha256"]):
            raise ValueError("Invalid evidence provenance")
        truth = gold_for(job)
        buckets = defaultdict(list)
        for uid, label in truth.items():
            buckets[label].append(uid)
        truth_pairs = pair_set(buckets.values())
        for arm in found:
            row = read_json(folder/f"{arm}.json")
            run.valid_arm(folder, arm, meta["identity"], meta["evidence_sha256"])
            independent(row, job, folder, truth, truth_pairs)
            rows.append({**row, "seed": job["config"]["seed"]})
    return rows


def comparisons(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["id"]][row["arm"]] = row

    def compare(ordered_groups, newer, older):
        diff = []
        new_f1, old_f1 = [], []
        for group in ordered_groups:
            if newer not in group:
                continue
            row = group[newer]
            if older in group:
                old = group[older]["f1"]
            elif older in row["baseline"]:
                old = row["baseline"][older]["f1"]
            else:
                continue
            new_f1.append(row["f1"])
            old_f1.append(old)
            diff.append(row["f1"]-old)
        return dict(new_f1=mean(new_f1), old_f1=mean(old_f1), mean_gain_pp=100*mean(diff),
                    wins=sum(x>0 for x in diff), ties=sum(x==0 for x in diff),
                    losses=sum(x<0 for x in diff)) if diff else {}

    return {f"{a}_over_{b}": compare(grouped.values(), a, b) for a,b in (
        ("average", "v1"), ("consistent_average", "v1"), ("signed", "v1"), ("f1", "v1"),
        ("f1", "graphcr"), ("f1", "consistent_average"), ("f1", "signed"),
        ("consistent_average", "average"), ("signed", "consistent_average"))}


def write_results(out, dev, repeat, status):
    rows = dev+repeat
    by_seed = {seed:comparisons([r for r in rows if r["seed"] == seed])
               for seed in sorted({r["seed"] for r in rows})}
    groups = {}
    for key in ("dataset", "corpus"):
        values = defaultdict(list)
        for row in repeat:
            ds = row["dataset"]
            values[("dexter" if ds.startswith("dexter") else ds) if key == "corpus" else ds].append(row)
        groups[key] = {name:comparisons(members) for name,members in sorted(values.items())}
    repeated_f1 = [values["f1_over_v1"]["new_f1"] for seed, values in by_seed.items()
                   if seed != 31 and values["f1_over_v1"]]
    info = dict(status=status, development=comparisons(dev), repeated=comparisons(repeat), by_seed=by_seed,
                repeated_strata=groups, by_seed_f1_sd=stdev(repeated_f1) if len(repeated_f1)>1 else None,
                development_arms=len(dev), repeated_arms=len(repeat), rows=rows)
    run.save(out/"results.json", info)
    if rows:
        columns = ["id","dataset","threshold","seed","arm","tp","fp","fn","precision","recall","f1",
                   "gain_pp","added_tp","added_fp","added_pair_precision","candidate_recall","accepted",
                   "harmful_merges","largest_recovered_cluster","largest_pair_exposure","seconds","peak_ram_bytes"]
        with run.atomic_file(out/"results.csv") as temp, temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return info


