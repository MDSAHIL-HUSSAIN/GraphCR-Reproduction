"""Build portable V2 evidence caches, then evaluate separate recovery arms."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

# Set before importing numerical libraries, including when invoked directly.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "GRAPHCR_INNER_JOBS"):
    os.environ[name] = "1"

import numpy as np
import psutil

from inputs import ROOT, file_hash, jobs, load_input, ordered, read_json
from recovery import ARMS, Link, recover

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
CONFIG_DATA = read_json(CONFIG)
OUT = HERE / "development"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        with tmp.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    with atomic_file(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def code_hash():
    return digest({name: file_hash(HERE / name) for name in
                   ("config.json", "inputs.py", "evidence.py", "recovery.py", "evaluate.py", "run.py")})


def identity(job):
    from inputs import RAW, RELEASE
    artifact = RAW / f"{job['id']}.artifacts.json"
    return dict(job=job["config_hash"], graph=job["input_graph_checksum"],
                frozen_artifact=read_json(RELEASE)["files"][artifact.relative_to(ROOT).as_posix()]["sha256"],
                implementation=code_hash(), config=CONFIG_DATA)


def process_peak():
    p = psutil.Process().memory_info()
    if hasattr(p, "peak_wset"):
        return p.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def write_arrays(path, **arrays):
    with atomic_file(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def build_cache(job, data, folder, expected):
    from evidence import Evidence, FEATURES
    start = perf_counter()
    engine = Evidence(data, CONFIG_DATA)
    model, training_pairs, training_features, labels, cv = engine.train()
    candidates = engine.discover()
    member_lists = [[data["index"][uid] for uid in group] for group in data["groups"]]
    member = data["atom"]
    edges = defaultdict(Counter)
    for (u, v), channel in candidates.items():
        edges[ordered(member[u], member[v])][channel] += 1
    vetoes = {ordered(member[u], member[v]) for (u, v), label in data["ledger"].items()
              if not label and member[u] != member[v]}

    def rank(edge):
        counts = edges[edge]
        m = len(member_lists[edge[0]])*len(member_lists[edge[1]])
        return (-any(mask & 2 for mask in counts), -any(mask & 4 for mask in counts),
                -sum(counts.values())/m, edge)

    counts = Counter()
    bank = {}
    verification_pairs = []
    windows = {}
    at = 0
    for a, b in sorted(edges, key=rank):
        m = len(member_lists[a])*len(member_lists[b])
        if (a, b) in vetoes:
            counts["known_nonmatch"] += 1
        elif m > CONFIG_DATA["max_atomic_pairs"]:
            counts["atomic_verification_cap"] += 1
        elif at+m > CONFIG_DATA["max_verified_pairs"]:
            counts["total_verification_cap"] += 1
        else:
            pairs = np.asarray(list(product(member_lists[a], member_lists[b])), dtype=np.int32)
            pairs.sort(axis=1)
            verification_pairs.append(pairs)
            windows[a, b] = (at, at+m)
            at += m
    pairs = np.concatenate(verification_pairs) if verification_pairs else np.empty((0, 2), dtype=np.int32)
    del verification_pairs
    features = np.empty((at, len(FEATURES)), dtype=np.float32)
    scores = np.empty(at, dtype=np.float64)
    for lo in range(0, at, 4096):
        hi = min(at, lo+4096)
        features[lo:hi] = engine.features(pairs[lo:hi])
        scores[lo:hi] = model.predict_proba(features[lo:hi])[:, 1]
    for (a, b), (lo, hi) in windows.items():
        mass = float(scores[lo:hi].sum())
        bank[a, b] = Link(mass, hi-lo, mass/(hi-lo))

    candidate_rows = np.asarray([(*p, x) for p, x in sorted(candidates.items())],
                                dtype=np.int32).reshape(-1, 3)
    bank_keys = np.asarray(list(bank), dtype=np.int32).reshape(-1, 2)
    acquire_seconds = perf_counter()-start
    path = folder / "evidence.npz"
    write_arrays(path, record_ids=np.asarray(data["ids"]), fragment_owner=np.asarray(member),
                 raw_component=np.asarray(data["raw"]), filtered_component=np.asarray(data["filtered"]),
                 candidates=candidate_rows, train_pairs=training_pairs, train_features=training_features,
                 train_labels=labels, feature_names=np.asarray(FEATURES), verifier_coef=model.coef_,
                 verifier_intercept=model.intercept_, verifier_classes=model.classes_,
                 pairs=pairs, features=features, scores=scores, fragment_pairs=bank_keys,
                 fragment_windows=np.asarray(list(windows.values()), dtype=np.int32).reshape(-1, 2),
                 masses=np.asarray([x.mass for x in bank.values()]),
                 fragment_consistency=np.asarray([x.floor for x in bank.values()]),
                 counts=np.asarray([x.verified for x in bank.values()]),
                 vetoes=np.asarray(sorted(vetoes), dtype=np.int32).reshape(-1, 2),
                 skipped_fragment_pairs=np.asarray(sorted(edges.keys()-bank.keys()),
                                                   dtype=np.int32).reshape(-1, 2))
    meta = dict(identity=expected, evidence_sha256=file_hash(path),
                ledger_sha256=digest(sorted((*p, x) for p, x in data["ledger"].items())),
                verifier=cv, evidence_seconds=acquire_seconds, cache_seconds=perf_counter()-start,
                peak_ram_bytes=process_peak(), pairs=len(pairs), candidates=len(candidates),
                fragment_candidates=len(edges), verified_fragment_pairs=len(bank),
                skipped_fragment_candidates=dict(counts),
                candidate_channel_counts=dict(Counter(candidates.values())),
                retained_ledger_title_cosine=float(training_features[:, 0].mean()),
                candidate_title_cosine=float(features[:, 0].mean()) if len(features) else None,
                verifier_software={pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn")},
                zero_additional_oracle_queries=True)
    save(folder / "cache.json", meta)
    return candidates, bank, vetoes, meta


def load_cache(folder, expected, data):
    meta = read_json(folder / "cache.json")
    path = folder / "evidence.npz"
    if meta["identity"] != expected or file_hash(path) != meta["evidence_sha256"]:
        raise ValueError("Incompatible or corrupt V2 evidence cache")
    with np.load(path, allow_pickle=False) as f:
        if f["record_ids"].tolist() != data["ids"] or f["fragment_owner"].tolist() != data["atom"]:
            raise ValueError("Frozen record order or fragment membership mismatch")
        candidates = {(int(a), int(b)): int(channel) for a, b, channel in f["candidates"]}
        bank = {tuple(map(int, ids)): Link(float(m), int(n), float(q))
                for ids, m, n, q in zip(f["fragment_pairs"], f["masses"], f["counts"],
                                         f["fragment_consistency"])}
        vetoes = set(map(tuple, f["vetoes"].tolist()))
    return candidates, bank, vetoes, meta


def valid_arm(folder, arm, expected, evidence_sha):
    path = folder / f"{arm}.json"
    if not path.exists():
        return False
    row = read_json(path)
    if row["identity"] != expected or row["evidence_sha256"] != evidence_sha:
        raise ValueError(f"Stale completed result: {path}")
    for name, sha in row["files"].items():
        if file_hash(folder / name) != sha:
            raise ValueError(f"Corrupt completed artifact: {name}")
    return True


def run_job(job, out, stage):
    started = perf_counter()
    expected = identity(job)
    folder = out / job["id"]
    data = load_input(job)
    if (folder / "cache.json").exists():
        candidates, bank, vetoes, meta = load_cache(folder, expected, data)
    elif stage == "feasibility":
        candidates, bank, vetoes, meta = build_cache(job, data, folder, expected)
    else:
        raise ValueError("Missing frozen feasibility cache")

    from evaluate import audit_arm, diagnostics, gold_for
    # Gold is attached only to diagnostic/evaluation calls, never the verifier
    # or recovery functions. The gate is computed once across all graphs.
    truth = gold_for(job)
    diag = diagnostics(data, truth, candidates, bank, vetoes, CONFIG_DATA)
    if stage == "feasibility":
        save(folder/"feasibility.json", dict(id=job["id"], dataset=job["dataset"], threshold=job["threshold"],
             identity=expected, cache=meta, **diag, seconds=perf_counter()-started,
             peak_ram_bytes=process_peak()))
        return
    for arm in ARMS:
        if valid_arm(folder, arm, expected, meta["evidence_sha256"]):
            continue
        t0 = perf_counter()
        decisions = folder / f"{arm}.decisions.jsonl.gz"
        with atomic_file(decisions) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            atoms, history, counts = recover([len(g) for g in data["groups"]], bank, vetoes, arm,
                                             CONFIG_DATA, lambda row: stream.write(json.dumps(row)+"\n"))
        partition = [sorted(u for i in group for u in data["groups"][i]) for group in atoms]
        release = folder / f"{arm}.partition.json.gz"
        with atomic_file(release) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump({"partition": partition, "merge_checkpoint": history}, stream)
        timing = perf_counter()-t0
        timing_file = folder / f"{arm}.merge_audit.json"
        stats = audit_arm(data, partition, history, truth, diag, bank)
        save(timing_file, history)
        save(folder / f"{arm}.json", dict(id=job["id"], dataset=job["dataset"], threshold=job["threshold"],
             arm=arm, identity=expected, evidence_sha256=meta["evidence_sha256"],
             files={p.name: file_hash(p) for p in (release, decisions, timing_file)},
             **stats, oracle_queries=0, ledger_size=meta["verifier"]["labels"],
             baseline=diag["baseline"], candidate_recall=diag["retrieval_recall"],
             accessible_matches=diag["verified_fragment_tp"], rejection_reasons=counts,
             seconds=timing, peak_ram_bytes=process_peak()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("feasibility", "evaluate"))
    parser.add_argument("job")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run_job(next(j for j in jobs() if j["id"] == args.job), args.out.resolve(), args.stage)


if __name__ == "__main__":
    main()

