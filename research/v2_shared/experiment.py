"""Run shared-evidence V2 on frozen GraphCR/V1 inputs, then independently audit."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"v2"))
import run

import numpy as np

from engine import FEATURES, SharedEvidence, evidence_gate, project_graph
from inputs import ROOT, file_hash, jobs, ordered, owners, read_json
from recovery import ARMS, Link, recover

PROTOCOL = read_json(HERE/"protocol.json")
OUT = HERE/"development"
MODES = ("fixed", "record", "fragment")


def source_identity():
    return {name: file_hash(HERE/name) for name in ("engine.py", "experiment.py", "protocol.json")}


def windows_for(data, candidates, vetoes):
    cfg = run.CONFIG_DATA
    index, atom = data["index"], data["atom"]
    members = [[index[u] for u in group] for group in data["groups"]]
    edges = defaultdict(Counter)
    for (u, v), mask in candidates.items():
        edges[ordered(atom[u], atom[v])][mask] += 1

    def rank(edge):
        masks = edges[edge]
        exposure = len(members[edge[0]])*len(members[edge[1]])
        return (-any(m&2 for m in masks), -any(m&4 for m in masks),
                -sum(masks.values())/exposure, edge)

    chunks, keys, windows = [], [], []
    skips = Counter()
    stop = 0
    for a, b in sorted(edges, key=rank):
        count = len(members[a])*len(members[b])
        if (a, b) in vetoes:
            skips["known_nonmatch"] += 1
        elif count > cfg["max_atomic_pairs"]:
            skips["atomic_verification_cap"] += 1
        elif stop+count > cfg["max_verified_pairs"]:
            skips["total_verification_cap"] += 1
        else:
            block = np.asarray(list(product(members[a], members[b])), dtype=np.int32)
            block.sort(axis=1)
            chunks.append(block)
            keys.append((a, b))
            windows.append((stop, stop+count))
            stop += count
    pairs = np.concatenate(chunks) if chunks else np.empty((0, 2), dtype=np.int32)
    return pairs, np.asarray(keys).reshape(-1, 2), np.asarray(windows).reshape(-1, 2), dict(skips)


def fixed_inputs(job, data):
    folder = run.OUT/job["id"]
    meta = read_json(folder/"cache.json")
    source = folder/"evidence.npz"
    if meta["identity"] != run.identity(job) or file_hash(source) != meta["evidence_sha256"]:
        raise ValueError("Frozen candidate evidence identity differs")
    with np.load(source, allow_pickle=False) as frozen:
        if (frozen["record_ids"].tolist() != data["ids"]
                or frozen["fragment_owner"].tolist() != data["atom"]):
            raise ValueError("Frozen candidate record alignment differs")
        candidates = {(int(u), int(v)): int(mask) for u, v, mask in frozen["candidates"]}
        return (candidates, frozen["pairs"], frozen["fragment_pairs"],
                frozen["fragment_windows"], set(map(tuple, frozen["vetoes"].tolist())), meta["evidence_sha256"])


def pair_scopes(data, pairs):
    raw = np.asarray(data["raw"])
    discarded = np.asarray(data["discarded"], dtype=np.int64).reshape(-1, 2)
    width = len(raw)
    coded = pairs[:, 0].astype(np.int64)*width + pairs[:, 1]
    edged = np.isin(coded, discarded[:, 0]*width + discarded[:, 1])
    return np.where(edged, 0, np.where(raw[pairs[:, 0]] == raw[pairs[:, 1]], 1, 2)).astype(np.int8)


def score_pairs(engine, model, support, pairs, scopes):
    probabilities = np.zeros(len(pairs), dtype=np.float32)
    used = np.zeros_like(probabilities)
    supported = np.zeros(len(pairs), dtype=bool)
    if model is None:
        return used, probabilities, supported
    for lo in range(0, len(pairs), 4096):
        hi = min(lo+4096, len(pairs))
        x = engine.features(pairs[lo:hi])
        raw = model.predict_proba(x)[:, 1]
        ok = evidence_gate(x, scopes[lo:hi], PROTOCOL)
        ok[ok] = support.accepts(x[ok]) if ok.any() else []
        probabilities[lo:hi], supported[lo:hi] = raw, ok
        used[lo:hi] = np.where(ok, raw, 0.)
    return used, probabilities, supported


def independent_counts(assignment, reference):
    joint = np.unique(assignment.astype(np.int64)*len(reference)+reference, return_counts=True)[1]
    def choose(counts):
        return int((counts*(counts-1)//2).sum())
    tp = choose(joint)
    return tp, choose(np.bincount(assignment))-tp, choose(np.bincount(reference))-tp


def run_job(job, mode, arms, out):
    start = perf_counter()
    seed = job["config"]["seed"]
    if seed == 31:
        identity = run.identity(job)
        data = run.load_input(job)
    else:
        from repeated import load, registered
        if mode == "fixed":
            raise ValueError("The frozen candidate control is available for seed 31 only")
        identity = registered(job)
        data = load(job)
    folder = out/mode/job["id"]
    expected = dict(source=source_identity(), frozen=identity, v2=run.code_hash(), mode=mode,
                    software={pkg:version(pkg) for pkg in ("numpy", "scipy", "scikit-learn")})
    receipt = folder/"result.json"
    if receipt.is_file():
        previous = read_json(receipt)
        if previous["identity"] != expected or any(file_hash(folder/name) != sha
                                                   for name, sha in previous["files"].items()):
            raise ValueError(f"Stale or corrupt result at {receipt}")
        if set(arms) <= previous["arms"].keys():
            return previous
        arms = tuple(dict.fromkeys((*previous["arms"], *arms)))
    setup = perf_counter()
    records, audit = project_graph(ROOT/job["input_graph"], data["ids"])
    engine = SharedEvidence(records, data, PROTOCOL)
    model, support, train_x, train_pairs, labels, fit = engine.train(seed)
    vetoes = {ordered(data["atom"][u], data["atom"][v]) for (u, v), label in data["ledger"].items()
              if not label and data["atom"][u] != data["atom"][v]}
    skipped = {}
    if mode == "fixed":
        candidates, pairs, edges, bounds, old_vetoes, cache_sha = fixed_inputs(job, data)
        if old_vetoes != vetoes:
            raise ValueError("Frozen veto ledger differs")
    else:
        candidates = engine.discover(mode == "fragment")
        pairs, edges, bounds, skipped = windows_for(data, candidates, vetoes)
        cache_sha = None
    scopes = pair_scopes(data, pairs)
    used, raw, supported = score_pairs(engine, model, support, pairs, scopes)
    masses = np.add.reduceat(used.astype(np.float64), bounds[:, 0]) if len(bounds) else np.empty(0)
    bank = {}
    for (a, b), (lo, hi), mass in zip(edges, bounds, masses):
        bank[int(a), int(b)] = Link(float(mass), int(hi-lo), float(mass/(hi-lo)))
    evidence_path = folder/"evidence.npz"
    fit_arrays = ({} if model is None else dict(coef=model.coef_, intercept=model.intercept_,
                                               classes=model.classes_, support_scale=support.scale))
    run.write_arrays(evidence_path, ids=np.asarray(data["ids"]), atom=np.asarray(data["atom"]),
                     candidates=np.asarray([(*pair, bits) for pair, bits in sorted(candidates.items())],
                                           dtype=np.int32).reshape(-1, 3),
                     train_pairs=train_pairs, train_features=train_x, labels=labels,
                     feature_names=np.asarray(FEATURES), pairs=pairs, edge_windows=bounds,
                     fragment_pairs=edges, pair_scope=scopes, score=used, raw_score=raw,
                     supported=supported, mass=masses,
                     vetoes=np.asarray(sorted(vetoes), dtype=np.int32).reshape(-1, 2), **fit_arrays)
    inference = {}
    sizes = [len(group) for group in data["groups"]]
    setup_seconds = perf_counter()-setup
    for arm in arms:
        t = perf_counter()
        parts, trace, rejections = recover(sizes, bank, vetoes, arm, run.CONFIG_DATA, lambda _: None)
        final = [sorted(u for group in part for u in data["groups"][group]) for part in parts]
        inference[arm] = final, trace, rejections, perf_counter()-t

    # Gold access starts after all candidate discovery, fitting and inference have completed.
    from evaluate import audit_arm, diagnostics, gold_for
    truth = gold_for(job)
    diag = diagnostics(data, truth, candidates, bank, vetoes, run.CONFIG_DATA)
    _, reference = np.unique([truth[u] for u in data["ids"]], return_inverse=True)
    pair_match = reference[pairs[:, 0]] == reference[pairs[:, 1]]
    report, assignments, written = {}, {}, [evidence_path]
    for arm, (final, trace, rejections, elapsed) in inference.items():
        assignment = np.asarray(owners(final, data["index"]), dtype=np.int32)
        checks = independent_counts(assignment, reference)
        metrics = audit_arm(data, final, trace, truth, diag, bank)
        if checks != tuple(metrics[k] for k in ("tp", "fp", "fn")):
            raise ValueError("Independent pair counts disagree")
        assignments[arm] = assignment
        trace_path = folder/f"{arm}.merge_trace.json"
        run.save(trace_path, trace)
        written.append(trace_path)
        pathological = PROTOCOL["local_gate"]
        report[arm] = dict(**metrics, seconds=elapsed, rejections=rejections,
                           harmful_large_merges=sum(row["pairs"] >= pathological["harmful_exposure_pairs"]
                             and row["true_pairs"]/row["pairs"] < pathological["harmful_exposure_precision"]
                             for row in trace))
    partitions = folder/"partitions.npz"
    run.write_arrays(partitions, ids=np.asarray(data["ids"]), **assignments)
    written.append(partitions)
    result = dict(id=job["id"], dataset=job["dataset"], threshold=job["threshold"], seed=seed,
                  identity=expected, frozen_candidate_sha256=cache_sha, attribute_audit=audit,
                  ledger_sha256=run.digest(sorted((*pair, value) for pair, value in data["ledger"].items())),
                  oracle_queries=0, fit=fit, evidence_seconds=setup_seconds, verification_skips=skipped,
                  peak_ram_bytes=run.process_peak(), seconds=perf_counter()-start, arms=report,
                  candidates=len(candidates), verified_pairs=len(pairs), diagnostics=diag,
                  evidence_scope={name:dict(pairs=int(where.sum()), supported=int((where&supported).sum()),
                      true=int((where&pair_match).sum()), supported_true=int((where&pair_match&supported).sum()))
                      for scope, name in enumerate(("direct_discarded", "same_raw", "disconnected"))
                      for where in [scopes == scope]},
                  files={p.name:file_hash(p) for p in written})
    run.save(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", default="all")
    parser.add_argument("--seed", type=int, choices=(31, 41, 59, 71), default=31)
    parser.add_argument("--mode", choices=MODES, default="fixed")
    parser.add_argument("--arms", choices=(*ARMS, "all"), default="f1")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    if opts.seed == 31:
        available = jobs()
    else:
        from repeated import manifest
        available = [j for j in manifest() if j["config"]["seed"] == opts.seed]
    selected = [job for job in available if opts.job in ("all", job["id"])]
    if not selected:
        parser.error("No matching frozen job")
    arms = ARMS if opts.arms == "all" else (opts.arms,)
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        from concurrent.futures import as_completed
        futures = {pool.submit(run_job, job, opts.mode, arms, opts.out.resolve()):job["id"] for job in selected}
        failures = []
        for task in as_completed(futures):
            try:
                result = task.result()
                print(result["id"], {k: round(v["f1"]*100, 4) for k, v in result["arms"].items()}, flush=True)
            except Exception as exc:
                print(f"{futures[task]}: {exc}", file=sys.stderr, flush=True)
                failures.append(futures[task])
        if failures:
            raise SystemExit(f"{len(failures)} failed jobs: {failures}")


if __name__ == "__main__":
    main()

