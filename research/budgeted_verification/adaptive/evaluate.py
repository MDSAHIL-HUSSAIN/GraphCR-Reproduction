"""Evaluate source-adaptive direct verification on frozen seed-31 artifacts."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "expanded"))
from study import (LIMIT, archive, audit_verification, checked_metrics, digest, fragment_bank,
                   gold_labels, index_partition, jobs, load, prepare, save, training_checkpoint)
from audit_study import pilot_proof
from retrieval import cosine
from scheduler import ProofScheduler, plan_queues
from verification import Components, pair, verify
import numpy as np

OUT = HERE / "results"
ARCHIVE = BASE / "expanded" / "results"


def build_queues(bank, raw, vectors, groups, owner, train):
    examples = sorted(bank)
    scores = {}
    for start in range(0, len(examples), 2048):
        pp = examples[start:start+2048]
        u, v = np.asarray(pp).T
        scores.update(zip(pp, map(float, cosine(vectors, u, v))))
    proof = Components(owner)
    for (u, v), y in train.items():
        if y:
            proof.join(u, v)
    proven = [{proof.find(u) for u in group} for group in groups]
    negatives = {pair(owner[u], owner[v]) for (u, v), y in train.items() if not y}
    return plan_queues(groups, owner, raw, bank, scores, proven, negatives, LIMIT)


def evaluate(job, mode, out):
    name = job["id"]
    start = perf_counter()
    data, folder, vectors, identifiers, raw, _ = prepare(job)
    frozen = [[data["index"][u] for u in group] for group in data["groups"]]
    archived = load(ARCHIVE / (name + ".json"))
    if archived["graph"] != job["input_graph_checksum"]:
        raise ValueError("Prior coverage artifact refers to another graph")
    checkpoint = training_checkpoint(name, data) if mode == "pilot" else None
    if mode == "pilot" and checkpoint is None:
        raise ValueError("Missing frozen 1,800-label checkpoint")
    groups, train = checkpoint if checkpoint else (frozen, dict(list(data["ledger"].items())[:1800]))
    archive_path = ARCHIVE / (name + ".banks.npz")
    if digest(archive_path) != archived["bank_artifact_sha256"]:
        raise ValueError("Candidate bank checksum mismatch")
    with np.load(archive_path, allow_pickle=False) as saved:
        if saved["record_ids"].tolist() != data["ids"]:
            raise ValueError("Record order mismatch")
        bank = {(int(u), int(v)): int(mask) for u, v, mask in saved["B"]}
        if checkpoint:
            # Profile proposals depend on the incumbent memberships.
            extra, _ = fragment_bank(vectors, identifiers, groups, data["filtered"], raw)
        else:
            extra = {(int(u), int(v)): int(mask) for u, v, mask in saved["C"]}
    if checkpoint:
        exact_archived, receipt = archive(job, data)
        if receipt != archived["archived_sha256"] or {
                p: b & 3 for p, b in bank.items() if b & 3} != {
                p: b & 3 for p, b in exact_archived.items() if b & 3}:
            raise ValueError("Source retrieval identities differ from their archived provenance")
    for p, mask in extra.items():
        bank[p] = bank.get(p, 0) | mask
    owner = index_partition(groups, range(len(data["ids"])))
    queues = build_queues(bank, raw, vectors, groups, owner, train)
    truth = {data["index"][u]: y for u, y in gold_labels(folder).items()}
    full = checked_metrics(frozen, truth)
    before = checked_metrics(groups, truth)
    if full != archived["incumbent"]:
        raise ValueError("Frozen partition metrics differ from the prior audit")
    results = {}
    for adaptive in (False, True):
        s = ProofScheduler(queues, lambda u, v: truth[u] == truth[v], adaptive)
        final, ledger, trace = verify(groups, s.candidates(), train, s.answer, 200, LIMIT)
        _, after = audit_verification(groups, final, [row for _, row in s.order], train, ledger, trace,
                                      dict(learning_labels=1800, verification_labels=200,
                                           max_queries_per_join=LIMIT), truth)
        stats = dict(s.stats)
        if sum(row["labels"] for row in stats.values()) != len(ledger):
            raise ValueError("Query accounting differs from oracle ledger")
        if checkpoint:
            literal = pilot_proof(groups, train, dict(partition=final, ledger=ledger, trace=trace,
                                                      metrics=after), truth)
        else:
            literal = None
        result = dict(metrics=after, label_count=len(ledger), added_tp=after["tp"]-before["tp"],
                      added_fp=after["fp"]-before["fp"],
                      gain_vs_full_pp=100*(after["f1"]-full["f1"]), source_queries=stats,
                      outcomes=Counter(t["outcome"] for t in trace), audit=literal)
        if checkpoint:
            result.update(ledger=ledger, trace=trace, partition=final)
        results["adaptive" if adaptive else "balanced"] = result
    output = dict(job=name, dataset=job["dataset"], mode=mode, full=full, incumbent=before, outcomes=results,
                  queues={k: len(v) for k, v in queues.items()}, wall_seconds=perf_counter()-start,
                  source={p: digest(HERE/p) for p in ("evaluate.py", "scheduler.py")},
                  archive_sha256=archived["bank_artifact_sha256"])
    save(out / f"{name}.{mode}.json", output)
    print(name, mode, [(k, r["added_tp"], r["label_count"], round(r["gain_vs_full_pp"], 4))
                        for k, r in results.items()], flush=True)


def summarize(out):
    rows = [load(out / f"{job['id']}.diagnostic.json") for job in jobs()]
    arms = {}
    for policy in ("adaptive", "balanced"):
        results = [r["outcomes"][policy] for r in rows]
        arms[policy] = dict(mean_gain_pp=mean(r["gain_vs_full_pp"] for r in results),
                            added_tp=sum(r["added_tp"] for r in results),
                            labels=sum(r["label_count"] for r in results))
    save(out / "summary.json", dict(diagnostics=len(rows), arms=arms, rows=rows,
                                   pilots=[load(p) for p in sorted(out.glob("*.pilot.json"))]))
    print(arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnostic", "pilot", "summarize"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize(args.out)
    else:
        evaluate(next(job for job in jobs() if job["id"] == args.job), args.mode, args.out)
