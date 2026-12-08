"""Measure shared retrieval banks before testing budgeted oracle joins."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import accumulate
from math import comb
import os
from pathlib import Path
import random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from run import (ROOT, REFS, RELEASE, audit_verification,
                 digest, checked_metrics, hash_value, load, load_gzip, save, validate_index)
sys.path.append(str(ROOT / "research/v2"))
from inputs import FIELDS, edge_rows, gold_labels, jobs, load_input, vertices
import numpy as np
import psutil
from retrieval import RAW, fragment_bank, project, ranked, record_vectors
from verification import Components, index_partition, pair, verify

BUDGETS = (25, 50, 100, 150, 200)
LIMIT = 20
FIELDS = {**FIELDS, "wdc": {**FIELDS["wdc"], "numeric": ("capacity", "spindle speed")}}


def peak_bytes():
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def archive(job, data):
    directory = ROOT / "research/v2/development" / job["id"]
    metadata = load(directory / "cache.json")
    check = metadata["identity"]
    artifact = ROOT / "research/refinement_runs/raw" / (job["id"] + ".artifacts.json")
    path = directory / "evidence.npz"
    if (check["job"] != job["config_hash"] or check["graph"] != job["input_graph_checksum"]
            or check["frozen_artifact"] != digest(artifact) or metadata["evidence_sha256"] != digest(path)):
        raise ValueError("Archived retrieval provenance differs")
    from hashlib import sha256
    import json
    sources = ROOT / "research/v2"
    hashed = {name: digest(sources/name) for name in (
        "config.json", "inputs.py", "evidence.py", "recovery.py", "evaluate.py", "run.py")}
    if check["implementation"] != sha256(json.dumps(hashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise ValueError("Archived retrieval code differs")
    with np.load(path, allow_pickle=False) as arrays:
        for key, values in (("record_ids", data["ids"]), ("fragment_owner", data["atom"]),
                            ("raw_component", data["raw"]), ("filtered_component", data["filtered"])):
            if arrays[key].tolist() != values:
                raise ValueError(f"Archived retrieval {key} differs")
        records = {(int(u), int(v)): int(bits) for u, v, bits in arrays["candidates"]}
    if (len(records) != metadata["candidates"] or
            any(u >= v or data["filtered"][u] == data["filtered"][v] or not 1 <= bits <= 7
                for (u, v), bits in records.items())):
        raise ValueError("Malformed archive candidate bank")
    return records, metadata["evidence_sha256"]


def prepare(job):
    start = perf_counter()
    data = load_input(job)
    folder = ROOT / job["input_graph"]
    idx = data["index"]
    t = perf_counter()
    props = {idx[u]: project(p, FIELDS[data["family"]]) for u, _, p in vertices(folder)}
    vectors, ids = record_vectors([props[i] for i in range(len(idx))])
    vector_seconds = perf_counter()-t
    # Tuple and shuffle order follow the archived V2 reconstruction. Verify its
    # component and discarded-edge totals against the prior GraphCR audit below.
    edges = list(edge_rows(folder))
    random.Random(31).shuffle(edges)
    discarded = set(data["discarded"])
    raw = {}
    for u, v, value in edges:
        if u in idx and v in idx and (p := pair(idx[u], idx[v])) in discarded:
            raw[p] = value
    if raw.keys() != discarded:
        raise ValueError("Missing raw edge evidence")
    return data, folder, vectors, ids, raw, dict(total_seconds=perf_counter()-start, vector_seconds=vector_seconds)


def legacy(bank, groups, raw):
    owner = index_partition(groups, (u for group in groups for u in group))
    best = {}
    for u, v in bank:
        key = pair(owner[u], owner[v])
        rank = (-raw[u,v], u, v)
        if key not in best or rank < best[key]:
            best[key] = rank
    return [(-s,u,v) for s,u,v in sorted(best.values())]


def describe(bank, groups, owner, labels, raw, incumbent):
    counts = [Counter(labels[u] for u in group) for group in groups]
    pure = Components(range(len(groups)))
    joined = Components(range(len(groups)))
    candidates = {pair(owner[u], owner[v]) for u,v in bank}
    stats = Counter()
    for u,v in bank:
        scope = "within_raw" if raw[u] == raw[v] else "across_raw"
        stats[f"record_pairs_{scope}"] += 1
        stats[f"true_record_pairs_{scope}"] += int(labels[u] == labels[v])
    for a,b in candidates:
        scope = "within_raw" if raw[groups[a][0]] == raw[groups[b][0]] else "across_raw"
        aa, bb = counts[a], counts[b]
        if len(aa) > len(bb):
            aa, bb = bb, aa
        mass = sum(n*bb.get(gold, 0) for gold,n in aa.items())
        stats[f"fragment_joins_{scope}"] += 1
        stats[f"implied_true_pairs_{scope}"] += mass
        if mass == len(groups[a])*len(groups[b]):
            stats[f"correct_joins_{scope}"] += 1
            stats[f"pure_direct_pair_mass_{scope}"] += mass
            pure.join(a,b)
        elif mass:
            stats[f"mixed_joins_{scope}"] += 1
        else:
            stats[f"all_false_joins_{scope}"] += 1
        joined.join(a,b)
    pure_cells = Counter((pure.find(owner[u]), y) for u,y in labels.items() if len(counts[owner[u]]) == 1)
    any_cells = Counter((joined.find(owner[u]), y) for u,y in labels.items())
    cap_by_entity = Counter()
    for (_, y), n in pure_cells.items():
        cap_by_entity[y] += comb(n, 2)
    for group, count in zip(groups, counts):
        if len(count) == 1:
            cap_by_entity[labels[group[0]]] -= comb(len(group), 2)
    upper = sum(cap_by_entity.values())
    arbitrary = sum(comb(n,2) for n in any_cells.values())-incumbent["tp"]
    true_records = stats["true_record_pairs_within_raw"]+stats["true_record_pairs_across_raw"]
    for scope in ("within_raw", "across_raw"):
        for key in ("record_pairs", "true_record_pairs", "fragment_joins", "implied_true_pairs",
                    "correct_joins", "mixed_joins", "all_false_joins", "pure_direct_pair_mass"):
            stats.setdefault(f"{key}_{scope}", 0)
    denom = 2*incumbent["tp"]+incumbent["fp"]+incumbent["fn"]
    ceiling = lambda gain: 100*(2*(incumbent["tp"]+gain)/(denom+gain)-incumbent["f1"])
    return dict(**stats, candidate_record_pairs=len(bank), candidate_fragment_joins=len(candidates),
                true_candidate_record_pairs=true_records, candidate_precision=true_records/len(bank) if bank else 0.,
                fn_pair_coverage=true_records/incumbent["fn"] if incumbent["fn"] else 0.,
                correct_joins=sum(stats[f"correct_joins_{s}"] for s in ("within_raw","across_raw")),
                contaminated_joins=sum(stats[f"mixed_joins_{s}"]+stats[f"all_false_joins_{s}"]
                                       for s in ("within_raw","across_raw")),
                pure_connected_pair_ceiling=upper, arbitrary_connected_pair_ceiling=arbitrary,
                optimistic_f1_gain_pp=ceiling(upper), arbitrary_connected_f1_ceiling_pp=ceiling(arbitrary)), cap_by_entity


def bounds(caps, groups, owner, truth, train):
    """Relax candidate order, vetoes, stage caps and negative queries for an upper bound."""
    proof = Components(truth)
    for (u,v), answer in train.items():
        if answer:
            proof.join(u,v)
    root_sizes, existing = defaultdict(Counter), Counter()
    for u, y in truth.items():
        if caps[y]:
            root = proof.find(u)
            root_sizes[y][root] += 1
            existing[y, root, owner[u]] += 1
    already = {y: sum(comb(n,2) for n in count.values()) for y,count in root_sizes.items()}
    for (y, _, _), n in existing.items():
        already[y] -= comb(n, 2)
    table = np.zeros(max(BUDGETS)+1, dtype=np.int64)
    for y, sizes in root_sizes.items():
        prefixes = list(accumulate(sorted(sizes.values(), reverse=True)[:len(table)]))
        start = min(already[y], caps[y])
        next_table = table + start
        mass = already[y]
        for cost in range(1, min(len(prefixes), len(table))):
            # The j-th positive answer can join at most j+1 original proof
            # components. The cross product is at most floor(union_size^2/4).
            mass += prefixes[cost]**2//4
            np.maximum(next_table[cost:], table[:-cost] + min(mass, caps[y]), out=next_table[cost:])
            if mass >= caps[y]:
                break
        table = next_table
    return {b: int(table[b]) for b in BUDGETS}


def replay(groups, bank, train, truth, budget, keep_trace=False):
    result, ledger, trace = verify(groups, bank, train, lambda u,v: truth[u] == truth[v], budget, LIMIT)
    policy = dict(learning_labels=len(train), verification_labels=budget, max_queries_per_join=LIMIT)
    before, after = audit_verification(groups, result, bank, train, ledger, trace, policy, truth)
    exposure = [event["exposure"] for event in trace if event["outcome"] == "accepted"]
    if after["tp"]-before["tp"] != sum(exposure):
        raise ValueError("Verified pair count differs from partition")
    added = after["tp"]-before["tp"]
    row = dict(budget=budget, queries=len(ledger), metrics=after, true_pairs_recovered=added,
               new_false_pairs=after["fp"]-before["fp"], pairs_per_label=added/len(ledger) if ledger else None,
               outcomes=dict(Counter(e["outcome"] for e in trace)), accepted=len(exposure),
               maximum_join_exposure=max(exposure, default=0))
    if keep_trace:
        row.update(trace=trace, ledger=ledger, partition=result)
    return row


def training_checkpoint(name, data):
    ref = load(REFS / name / "baseline.json")
    saved = BASE / "pilot" / name / "learning"
    if not saved.exists():
        return None
    # Recreate the parent run's frozen key instead of trusting the key in the
    # checkpoint itself. Re-evaluate all saved memberships after loading.
    release = load(RELEASE)
    frozen = ROOT / release["jobs"][name]["partitions_ledger_and_decisions"]
    man = load(REFS / "manifest.json")
    protocol = load(BASE / "protocol.json")
    key = hash_value(dict(job=ref["job"], reference=digest(REFS / name / "baseline.json"), protocol=protocol,
                          baseline_partition=digest(frozen), input_order=man["input_order_sha256"],
                          source={p: digest(BASE / p) for p in ("run.py", "verification.py")}))
    validate_index(saved, key)
    groups = [[data["index"][u] for u in group] for group in load_gzip(saved / "v1.json.gz")]
    answers = load_gzip(saved / "training.json.gz")["answers"]
    if len(answers) != 1800:
        raise ValueError("Checkpoint does not contain the 1,800-label arm")
    ledger = {pair(data["index"][u], data["index"][v]): y for u,v,y in answers}
    if len(ledger) != len(answers):
        raise ValueError("Checkpoint has duplicate oracle answers")
    return groups, ledger


def study(job, output, pilot_only=False):
    total_start = perf_counter()
    name = job["id"]
    data, folder, vectors, identifiers, raw_pairs, preparation = prepare(job)
    t = perf_counter()
    a = dict.fromkeys(raw_pairs, RAW)
    generation_a = perf_counter()-t
    t = perf_counter()
    b, archival_hash = archive(job, data)
    for p in a:
        b[p] = b.get(p, 0) | RAW
    generation_b = perf_counter()-t
    frozen = [[data["index"][u] for u in group] for group in data["groups"]]
    checkpoint = training_checkpoint(name, data)
    if pilot_only and checkpoint is None:
        raise ValueError("No compatible 1,800-label checkpoint")
    source_groups = checkpoint[0] if pilot_only else frozen
    t = perf_counter()
    c, scores = fragment_bank(vectors, identifiers, source_groups, data["filtered"], a)
    generation_c = perf_counter()-t
    # The inference side sees only record/fragment indices, graph evidence,
    # and the authorized ledger. Truth is read once for post-hoc metrics and
    # only passed to inference via the budgeted oracle callback in replay().
    truth = {data["index"][u]: y for u,y in gold_labels(folder).items()}
    full = checked_metrics(frozen, truth)
    if full != data["saved"]["robust"]:
        raise ValueError("Frozen full-budget partition differs from release")
    if pilot_only:
        groups, train = checkpoint
        owner = index_partition(groups, truth)
        before = checked_metrics(groups, truth)
        aa = replay(groups, legacy(a, groups, raw_pairs), train, truth, 200, keep_trace=True)
        prior = load(BASE/"pilot"/name/"final/result.json")
        if aa["metrics"] != prior["metrics"]["rf_v1_1800_verified"] or aa["queries"] != prior["verification_answers"]:
            raise ValueError("Existing discarded-edge pilot did not reproduce")
        rows = {}
        for label, bank, profile in (("A_reranked", a, {}), ("B", b, {}), ("C", c, scores)):
            order = ranked(bank, profile, raw_pairs, vectors, groups, owner, train, LIMIT)
            rows[label] = replay(groups, order, train, truth, 200, keep_trace=True)
        rows["A_legacy"] = aa
        with gzip.open(output/(name+".pilot_traces.json.gz"), "wt", encoding="utf-8") as stream:
            import json
            json.dump(rows, stream, separators=(",", ":"))
        for row in rows.values():
            for key in ("ledger", "trace", "partition"):
                del row[key]
            row.update(net_gain_pp=100*(row["metrics"]["f1"]-full["f1"]),
                       total_answers=1800+row["queries"])
        save(output/(name+".pilot.json"), dict(job=name, full_budget=full, reduced_budget=before,
             training_supervision_change_pp=100*(before["f1"]-full["f1"]), policies=rows))
        return
    groups = frozen
    owner = index_partition(groups, truth)
    # Conditional diagnostic on the frozen incumbent. Only the first 1,800
    # purchased answers are supplied to ranking and direct proof.
    train = dict(list(data["ledger"].items())[:1800])
    rows = []
    for label, bank, profile, runtime in (("A",a,{},generation_a), ("B",b,{},generation_b), ("C",c,scores,generation_c)):
        desc, caps = describe(bank, groups, owner, truth, data["raw"], full)
        started = perf_counter()
        order = ranked(bank, profile, raw_pairs, vectors, groups, owner, train, LIMIT)
        rank_seconds = perf_counter()-started
        started = perf_counter()
        curve = [replay(groups, order, train, truth, budget) for budget in BUDGETS]
        replay_seconds = perf_counter()-started
        ceiling = bounds(caps, groups, owner, truth, train)
        for point in curve:
            point["oracle_assisted_upper_true_pairs"] = ceiling[point["budget"]]
            if point["true_pairs_recovered"] > point["oracle_assisted_upper_true_pairs"]:
                raise ValueError("Verification result exceeded its optimistic bound")
        rows.append(dict(job=name, dataset=job["dataset"], threshold=job["threshold"], bank=label,
                         candidate_seconds=runtime, ranking_seconds=rank_seconds, five_budget_replays_seconds=replay_seconds,
                         worker_peak_ram_bytes=peak_bytes(), **desc, budget_curve=curve,
                         channels={str(key): n for key,n in sorted(Counter(bank.values()).items())}))
    prior = load(BASE / "diagnostics" / name / "coverage.json")
    if (rows[0]["candidate_fragment_joins"] != prior["candidate_fragment_pairs"]
            or rows[0]["arbitrary_connected_pair_ceiling"] != prior["candidate_connected_additional_true_pair_ceiling"]
            or rows[0]["implied_true_pairs_within_raw"] != prior["direct_candidate_true_pair_mass"]):
        raise ValueError("Raw candidate coverage does not reproduce the prior GraphCR audit")
    reference = rows[0]
    for row in rows:
        row["incremental_true_record_pairs_vs_A"] = row["true_candidate_record_pairs"]-reference["true_candidate_record_pairs"]
        row["incremental_pure_ceiling_vs_A"] = row["pure_connected_pair_ceiling"]-reference["pure_connected_pair_ceiling"]
    original_order = legacy(a, groups, raw_pairs)
    legacy_curve = [replay(groups, original_order, train, truth, cap) for cap in BUDGETS]
    cache = output/(name+".banks.npz")
    temporary = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, record_ids=np.asarray(data["ids"]),
            **{key: np.asarray([(*p, mask) for p,mask in sorted(bank.items())], dtype=np.int32).reshape(-1,3)
               for key,bank in (("A",a), ("B",b), ("C",c))})
    temporary.replace(cache)
    save(output/(name+".json"), dict(job=name, graph=job["input_graph_checksum"], archived_sha256=archival_hash,
         incumbent=full, rows=rows, legacy_curve=legacy_curve, preparation=preparation,
         bank_artifact_sha256=digest(cache), source={p: digest(HERE/p) for p in ("study.py", "retrieval.py")},
         worker_seconds=perf_counter()-total_start, worker_peak_ram_bytes=peak_bytes(),
         row_provenance="record-level masks: 1 text, 2 identifier, 4 raw, 8 profile"))
    print(name, [(r["bank"], r["pure_connected_pair_ceiling"], r["budget_curve"][-1]["true_pairs_recovered"]) for r in rows],
          flush=True)


def summarize(out):
    files = [load(out/(job["id"]+".json")) for job in jobs()]
    for entry in files:
        if entry["bank_artifact_sha256"] != digest(out/(entry["job"]+".banks.npz")):
            raise ValueError("Candidate artifact checksum mismatch")
    rows = [row for file in files for row in file["rows"]]
    save(out/"candidate_coverage.json", dict(graphs=files, experiments=len(rows), budgets=BUDGETS,
         rolling_pilots=[load(path) for path in sorted(out.glob("*.pilot.json"))]))
    for filename, records in (
            ("candidate_coverage.csv", [{k:v for k,v in row.items() if k not in ("budget_curve", "channels")} for row in rows]),
            ("budget_efficiency.csv", [dict(job=row["job"], dataset=row["dataset"], threshold=row["threshold"],
             bank=row["bank"], **{k:v for k,v in point.items() if k not in ("metrics","outcomes")},
             **point["metrics"]) for row in rows for point in row["budget_curve"]])):
        with (out/filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("graph", "pilot", "summarize"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        summarize(args.out)
    else:
        study(next(job for job in jobs() if job["id"] == args.job), args.out, args.mode == "pilot")
