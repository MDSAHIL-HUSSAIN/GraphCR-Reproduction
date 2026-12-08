"""Independently audit saved candidate populations and pilot merge proofs."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import gzip
import json
import sys

from study import HERE, ROOT, digest, gold_labels, jobs, load, load_input, save, training_checkpoint
import numpy as np
from verification import pair


def pairs(groups):
    return {pair(u,v) for group in groups for u,v in combinations(group, 2)}


def partition_set(groups, truth):
    records = [u for group in groups for u in group]
    if len(records) != len(truth) or set(records) != truth.keys():
        raise ValueError("Incomplete or overlapping pilot partition")
    return {tuple(sorted(group)) for group in groups}


def pilot_proof(groups, train, policy, truth):
    original = partition_set(groups, truth)
    final = partition_set(policy["partition"], truth)
    paid = {(u,v): y for u,v,y in policy["ledger"]}
    if (train.keys() & paid.keys() or len(train) != 1800 or len(paid) != len(policy["ledger"])
            or len(paid) > 200):
        raise ValueError("Pilot exhausted or duplicated its oracle budget")
    cert = defaultdict(set)
    for ledger in (train, paid):
        if any(y != (truth[u] == truth[v]) for (u,v), y in ledger.items()):
            raise ValueError("Oracle ledger answer differs from the benchmark")
    for (u,v), y in train.items():
        if y:
            cert[u].add(v)
            cert[v].add(u)
    cursor = 0
    active = {i: set(group) for i,group in enumerate(groups)}
    exposure = 0
    for step in policy["trace"]:
        start, cursor = cursor, cursor+step["new_queries"]
        if cursor > len(paid) or step["new_queries"] > 20:
            raise ValueError("Invalid per-join budget")
        new = policy["ledger"][start:cursor]
        for u,v,y in new:
            if y:
                cert[u].add(v)
                cert[v].add(u)
        if step["outcome"] != "accepted":
            continue
        a,b = step["clusters_before"]
        left, right = active.pop(a), active.pop(b)
        if (any(not ((u in left and v in right) or (u in right and v in left)) for u,v,_ in new)
                or len(left)*len(right) != step["exposure"]):
            raise ValueError("Accepted trace differs from its implied pairs")
        united = left | right
        reachable = set()
        stack = [min(united)]
        while stack:
            u = stack.pop()
            if u not in reachable:
                reachable.add(u)
                stack.extend(cert[u]-reachable)
        if not united <= reachable:
            raise ValueError("Accepted join lacks an oracle-only proof")
        active[step["cluster_after"]] = united
        exposure += step["exposure"]
    predicted = pairs(final)
    baseline = pairs(original)
    if (cursor != len(paid) or partition_set(active.values(), truth) != final or
            not baseline <= predicted or len(predicted-baseline) != exposure or
            any(truth[u] != truth[v] for u,v in predicted-baseline)):
        raise ValueError("Saved partition and audited merge trace disagree")
    gold_groups = defaultdict(list)
    for u,y in truth.items():
        gold_groups[y].append(u)
    actual = pairs(gold_groups.values())
    tp, fp, fn = len(predicted & actual), len(predicted-actual), len(actual-predicted)
    metrics = policy["metrics"]
    if (tp, fp, fn) != (metrics["tp"], metrics["fp"], metrics["fn"]) or metrics["f1"] != 2*tp/(2*tp+fp+fn):
        raise ValueError("Literal pair enumeration disagrees with pilot metrics")
    return dict(query_count=cursor, added_true_pairs=exposure, added_false_pairs=0, tp=tp, fp=fp, fn=fn)


def audit(directory):
    source = load(directory/"candidate_coverage.json")
    expected = {(g["job"], r["bank"]) for g in source["graphs"] for r in g["rows"]}
    with (directory/"candidate_coverage.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    with (directory/"budget_efficiency.csv").open(newline="", encoding="utf-8") as stream:
        budget_rows = list(csv.DictReader(stream))
    if ({(r["job"],r["bank"]) for r in csv_rows} != expected or len(csv_rows) != 39 or len(budget_rows) != 195):
        raise ValueError("Incomplete or duplicate CSV coverage")
    candidate_csv = {(r["job"], r["bank"]): r for r in csv_rows}
    curve_csv = {(r["job"], r["bank"], int(r["budget"])): r for r in budget_rows}
    if len(curve_csv) != len(budget_rows):
        raise ValueError("Duplicate verification-budget row")

    def matches(row, expected_values):
        return all(row.get(k) == ("" if v is None else str(v)) for k,v in expected_values.items())

    receipts, pilot = [], {}
    for job in jobs():
        name = job["id"]
        row = load(directory/(name+".json"))
        filename = directory/(name+".banks.npz")
        if digest(filename) != row["bank_artifact_sha256"]:
            raise ValueError("Candidate bank checksum differs")
        gold = gold_labels(ROOT/job["input_graph"])
        with np.load(filename, allow_pickle=False) as artifact:
            ids = artifact["record_ids"].tolist()
            if set(ids) != gold.keys() or len(ids) != len(gold):
                raise ValueError("Bank record IDs differ from the benchmark")
            truth = {i: gold[u] for i,u in enumerate(ids)}
            for bank in row["rows"]:
                if not matches(candidate_csv[name,bank["bank"]], {k:v for k,v in bank.items()
                                                                 if k not in ("budget_curve", "channels")}):
                    raise ValueError("Coverage CSV values differ from source metrics")
                for point in bank["budget_curve"]:
                    exported = curve_csv[name,bank["bank"],point["budget"]]
                    if not matches(exported, {**point["metrics"], **{k:v for k,v in point.items()
                                                                     if k not in ("metrics", "outcomes")}}):
                        raise ValueError("Budget CSV values differ from source metrics")
                candidates = artifact[bank["bank"]]
                pu, pv, flags = candidates.T
                true = sum(truth[int(u)] == truth[int(v)] for u,v in zip(pu,pv))
                symbols = Counter(map(str, flags))
                if (len(set(zip(pu,pv))) != len(candidates) or not np.all(pu < pv)
                        or len(candidates) != bank["candidate_record_pairs"]
                        or true != bank["true_candidate_record_pairs"] or symbols != bank["channels"]):
                    raise ValueError("Independent candidate population count differs")
                receipts.append(dict(job=name, bank=bank["bank"], candidates=len(candidates), true_records=true))
        trace = directory/(name+".pilot_traces.json.gz")
        if trace.exists():
            groups, train = training_checkpoint(name, load_input(job))
            with gzip.open(trace, "rt", encoding="utf-8") as stream:
                policies = json.load(stream)
            pilot[name] = {p: pilot_proof(groups, train, t, truth) for p,t in policies.items()}
    save(directory/"independent_audit.json", dict(candidate_banks=receipts, pilot_proofs=pilot,
         csv_candidate_rows=len(csv_rows), csv_budget_rows=len(budget_rows), status="verified"))
    print(f"Verified {len(receipts)} banks, {len(budget_rows)} curve rows, {sum(map(len,pilot.values()))} pilot proofs")


if __name__ == "__main__":
    from pathlib import Path
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/"results")
