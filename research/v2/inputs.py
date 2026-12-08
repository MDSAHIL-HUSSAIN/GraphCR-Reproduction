"""Verified seed-31 inputs and the attribute projection used by inference."""
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "research/releases/GraphCR-Refinement-v1.0/RELEASE_MANIFEST.json"
MANIFEST = ROOT / "research/refinement_runs/manifest.json"
RAW = MANIFEST.parent / "raw"

# Only source product/catalogue fields. FAMER-derived keys and record/gold IDs
# are deliberately excluded from evidence.
FIELDS = {
    "dexter": {
        "title": ("<page title>", "name"),
        "brand": ("brand", "brand name", "manufacturer"),
        "description": ("short description", "product description"),
        "model": ("model", "model id", "model number", "manufacturer part number"),
        "catalogue": ("ean", "upc", "gtin"),
        "numeric": ("effective pixels", "megapixel", "megapixels"),
    },
    "musicbrainz": {
        "title": ("title",), "brand": ("artist",), "description": ("album",),
        "model": (), "catalogue": (), "numeric": ("length",), "track": ("number",),
    },
    "wdc": {
        "title": ("title",), "brand": ("brand", "manufacturer"),
        "description": ("description",), "model": ("part number",),
        "catalogue": (), "numeric": ("capacity", "spindle speed"),
    },
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_hash(path):
    digest = hashlib.sha256()
    for file in sorted((f for f in path.rglob("*") if f.is_file()),
                       key=lambda f: f.relative_to(path).as_posix().lower()):
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
    return digest.hexdigest()


def jobs():
    release = read_json(RELEASE)
    if file_hash(MANIFEST) != release["development_campaign_manifest_sha256"]:
        raise ValueError("Frozen development manifest mismatch")
    rows = read_json(MANIFEST)
    if len(rows) != 13 or len({row["id"] for row in rows}) != 13:
        raise ValueError("Expected all 13 frozen configurations")
    return rows


def project(props, family):
    return {key: next((str(props[field]) for field in aliases
                       if props.get(field) is not None and str(props[field]).strip()), "")
            for key, aliases in FIELDS[family].items()}


def vertices(folder):
    if (folder / "vertices.json").exists():
        with (folder / "vertices.json").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                yield row["id"], row["data"]["srcId"], row["data"]
        return
    with (folder / "metadata.csv").open(encoding="utf-8", newline="") as stream:
        schema = {row[1]: [field.rsplit(":", 1)[0] for field in row[2].split(",")]
                  for row in csv.reader(stream, delimiter=";") if row[0] == "v"}
    for path in sorted((folder / "vertices.csv").iterdir()):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                uid, _, source, props, *_ = re.split(r"(?<!\\);", line)
                yield uid, source, dict(zip(schema[source], re.split(r"(?<!\\)\|", props)))


def gold_labels(folder):
    key = "recId" if (folder / "vertices.json").exists() else "gtId"
    return {uid: str(props[key]) for uid, _, props in vertices(folder)}


def edge_rows(folder):
    if (folder / "edges.json").exists():
        with (folder / "edges.json").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                yield row["source"], row["target"], float(row["data"]["value"])
        return
    for path in sorted((folder / "edges.csv").iterdir()):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream, delimiter=";"):
                yield row[2], row[3], float(row[5])


def ordered(a, b):
    return (a, b) if a < b else (b, a)


def components(n, edges):
    parents = list(range(n))

    def root(a):
        while a != parents[a]:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    for a, b in edges:
        x, y = ordered(root(a), root(b))
        parents[y] = x
    return [root(a) for a in range(n)]


def owners(groups, index):
    owner = [-1] * len(index)
    for i, group in enumerate(groups):
        if not group:
            raise ValueError("Empty partition group")
        for uid in group:
            j = index[uid]
            if owner[j] != -1:
                raise ValueError("Duplicate record")
            owner[j] = i
    if -1 in owner:
        raise ValueError("Missing record")
    return owner


def load_input(job):
    release = read_json(RELEASE)
    folder = ROOT / job["input_graph"]
    checksum = job["input_graph_checksum"]
    if release["benchmark_graphs"][job["input_graph"]] != checksum or graph_hash(folder) != checksum:
        raise ValueError("Frozen graph checksum mismatch")
    artifacts = RAW / f"{job['id']}.artifacts.json"
    result = RAW / f"{job['id']}.json"
    for path in (artifacts, result):
        expected = release["files"][path.relative_to(ROOT).as_posix()]["sha256"]
        if file_hash(path) != expected:
            raise ValueError(f"Frozen result checksum mismatch: {path.name}")
    stored = read_json(artifacts)
    if stored["config_hash"] != job["config_hash"] or job["config"]["seed"] != 31:
        raise ValueError("Seed-31 experiment identity mismatch")
    family = job["dataset"].split("_")[0]
    rows = sorted((uid, source, project(props, family))
                  for uid, source, props in vertices(folder))
    ids, sources, attributes = map(list, zip(*rows))
    index = {uid: i for i, uid in enumerate(ids)}
    if len(index) != len(rows):
        raise ValueError("Duplicate input IDs")
    groups = sorted(sorted(group) for group in stored["partitions"]["robust"])
    atom = owners(groups, index)
    ledger = {ordered(index[u], index[v]): int(label)
              for u, v, label in stored["queried_labels"]}
    if (len(ledger) != len(stored["queried_labels"]) or len(ledger) != 2000
            or any(u == v or label not in (0, 1) for (u, v), label in ledger.items())):
        raise ValueError("Invalid frozen oracle ledger")
    input_edges = list(edge_rows(folder))
    random.Random(31).shuffle(input_edges)
    weights = {ordered(index[u], index[v]): w for u, v, w in input_edges
               if u in index and v in index}
    del input_edges
    best = defaultdict(lambda: float("-inf"))
    for (u, v), weight in weights.items():
        best[u, sources[v]] = max(weight, best[u, sources[v]])
        best[v, sources[u]] = max(weight, best[v, sources[u]])
    kept = {p for p, w in weights.items()
            if w == best[p[0], sources[p[1]]] or w == best[p[1], sources[p[0]]]}
    if not ledger.keys() <= kept:
        raise ValueError("Ledger pair outside reconstructed filtering")
    raw = components(len(index), weights)
    filtered = components(len(index), kept)
    if any(len({filtered[index[uid]] for uid in g}) != 1 for g in groups):
        raise ValueError("V1 fragment outside reconstructed filtering")
    discarded = [p for p in weights if filtered[p[0]] != filtered[p[1]]]
    return dict(ids=ids, index=index, attributes=attributes, groups=groups, atom=atom,
                ledger=ledger, raw=raw, filtered=filtered, discarded=discarded,
                baseline=stored["partitions"]["graphcr"], saved=read_json(result)["arms"],
                artifact_sha256=file_hash(artifacts), family=family)

