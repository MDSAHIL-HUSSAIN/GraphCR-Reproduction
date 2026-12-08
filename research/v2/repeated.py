"""Read the frozen repeated-seed V1 partitions, ledgers and graph components."""
import gzip
import json

from inputs import ROOT, RELEASE, components, file_hash, jobs, load_input, ordered, owners, read_json

CONFIRM = ROOT / "research/confirmation_runs"


def manifest():
    release = read_json(RELEASE)
    source = CONFIRM/"manifest.json"
    if file_hash(source) != release["confirmation_campaign_manifest_sha256"]:
        raise ValueError("Frozen repeated-seed manifest hash differs")
    rows = read_json(source)["jobs"]
    keys = {(j["id"].rsplit("_", 1)[0], j["config"]["seed"]) for j in rows}
    graph_keys = {j["id"].rsplit("_", 1)[0] for j in jobs()}
    if len(rows) != 39 or keys != {(g, s) for g in graph_keys for s in [41, 59, 71]}:
        raise ValueError("Incomplete or duplicate repeated run requests")
    return rows


def artifacts(job):
    cache = CONFIRM/"checkpoints"/job["learning_cache_key"]
    results = CONFIRM/"results"/job["id"]
    return dict(oracle=cache/"oracle.json.gz", baseline=cache/"incumbent.json.gz",
                graph=cache/"graph_and_learning.jsonl.gz", v1=results/"robust/partition.json.gz",
                metrics=results/"audit.json")


def registered(job):
    release = read_json(RELEASE)
    return {name: release["files"][path.relative_to(ROOT).as_posix()]["sha256"]
            for name, path in artifacts(job).items()}


def load(job):
    recorded = registered(job)
    paths = artifacts(job)
    for name, path in paths.items():
        if file_hash(path) != recorded[name]:
            raise ValueError(f"Frozen repeated-seed artifact mismatch: {path}")
    base_id = job["id"].rsplit("_", 1)[0]+"_31"
    base = next(j for j in jobs() if j["id"] == base_id)
    if base["input_graph_checksum"] != job["input_graph_checksum"]:
        raise ValueError("Repeated-seed graph differs")
    data = load_input(base)
    index = data["index"]
    n = len(index)
    raw, filtered = set(), set()
    with gzip.open(paths["graph"], "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] in ("input_component", "filtered_component"):
                target = raw if row["kind"] == "input_component" else filtered
                target.update(ordered(index[u], index[v]) for u, v, _ in row["edges"])
    data["raw"] = components(n, raw)
    data["filtered"] = components(n, filtered)
    data["discarded"] = sorted(p for p in raw if data["filtered"][p[0]] != data["filtered"][p[1]])

    def gz(key):
        with gzip.open(paths[key], "rt", encoding="utf-8") as stream:
            return json.load(stream)

    rows = gz("oracle")["unique_answers"]
    data["ledger"] = {ordered(index[u], index[v]): int(label) for u, v, label in rows}
    if (len(rows) != 2000 or len(data["ledger"]) != 2000 or not data["ledger"].keys() <= filtered
            or any(u == v or y not in (0, 1) for (u, v), y in data["ledger"].items())):
        raise ValueError("Repeated-seed ledger against frozen edge record failed")
    data["groups"] = sorted(sorted(group) for group in gz("v1"))
    data["baseline"] = gz("baseline")
    data["atom"] = owners(data["groups"], index)
    data["saved"] = read_json(paths["metrics"])["arms"]
    data["artifact_sha256"] = recorded["v1"]
    if any(len({data["filtered"][index[uid]] for uid in group}) != 1 for group in data["groups"]):
        raise ValueError("Repeated-seed V1 groups cross the frozen GraphCR scope")
    return data

