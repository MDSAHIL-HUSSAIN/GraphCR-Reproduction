"""Prepare checksum-pinned benchmarks and separate graph inputs from reference truth."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data" / "independent_validation"
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
CITATION_FIELDS = {"author", "title", "journal", "booktitle", "date", "year", "volume", "pages"}
ARCHIVE_PREFIX = "geographicalSettelments/"


@dataclass(frozen=True)
class Record:
    identifier: str
    source: str
    text: str
    location: tuple[float, float] | None = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def anonymized_id(dataset, identifier):
    return hashlib.sha256(f"{dataset}:{identifier}".encode()).hexdigest()


def location(data):
    if "lat" not in data or "lon" not in data:
        return None
    lat, lon = float(data["lat"]), float(data["lon"])
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def fetch(dataset, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for filename, descriptor in PROTOCOL["datasets"][dataset]["files"].items():
        path = cache / filename
        if path.exists() and digest(path) == descriptor["sha256"]:
            continue
        if path.exists():
            raise ValueError(f"Download checksum mismatch for {path}. Preserve or relocate it before retrying.")
        with urlopen(descriptor["url"], timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != descriptor["sha256"]:
            raise ValueError(f"Remote bytes changed for {filename}")
        path.write_bytes(payload)


def read_records(dataset, cache):
    if dataset == "settlements":
        with ZipFile(cache / "geographicalSettelments.zip") as archive:
            rows = [json.loads(line) for line in archive.read(ARCHIVE_PREFIX + "settlements.json").splitlines()]
        records = [
            Record(str(row["id"]), row["data"]["ontology"], normalize(row["data"]["label"]),
                   location(row["data"]))
            for row in rows
        ]
    else:
        tree = ElementTree.parse(cache / "CORA.xml")
        records = []
        for element in tree.getroot():
            if element.tag != "NEWREFERENCE":
                raise ValueError(f"Unexpected Cora record tag {element.tag}")
            # Free text between tags has a citation key. Only consume named field values.
            fields = [
                " ".join(child.itertext()) for child in element if child.tag.casefold() in CITATION_FIELDS
            ]
            records.append(Record(element.attrib["id"], "cora", normalize(" ".join(fields))))
    if len(records) != PROTOCOL["datasets"][dataset]["record_count"]:
        raise ValueError("Unexpected benchmark record coverage")
    if len({record.identifier for record in records}) != len(records):
        raise ValueError("Duplicate record identifiers")
    return sorted(records, key=lambda row: anonymized_id(dataset, row.identifier))


def read_reference(dataset, cache, records):
    record_ids = {record.identifier for record in records}
    reference = nx.Graph()
    reference.add_nodes_from(record_ids)
    if dataset == "settlements":
        with ZipFile(cache / "geographicalSettelments.zip") as archive:
            labels = archive.read(ARCHIVE_PREFIX + "combinedSettlements(PerfectMatch).json")
        groups = [list(map(str, json.loads(line)["data"]["clusteredVertices"])) for line in labels.splitlines()]
        memberships = Counter(record for group in groups for record in group)
        if set(memberships) != record_ids or any(count != 1 for record, count in memberships.items()
                                                 if record != "4216"):
            raise ValueError("Unexpected overlap or coverage in geographic reference")
        if memberships["4216"] != 2 or ["4216"] not in groups:
            raise ValueError("Expected documented duplicate singleton for record 4216")
        for group in groups:
            reference.add_edges_from((group[0], other) for other in group[1:])
        expected_pairs = 4391
    else:
        with (cache / "cora_gold.csv").open(encoding="utf-8", newline="") as stream:
            reference.add_edges_from((row["id1"], row["id2"]) for row in csv.DictReader(stream, delimiter=";"))
        expected_pairs = reference.number_of_edges()
    groups = sorted(tuple(sorted(group)) for group in nx.connected_components(reference))
    if set(reference) != record_ids or sum(math.comb(len(group), 2) for group in groups) != expected_pairs:
        raise ValueError("Reference closure or coverage differs from documented matching pairs")
    return {
        anonymized_id(dataset, member): f"entity-{index}"
        for index, group in enumerate(groups)
        for member in group
    }


def geo_scores(scores, source, targets):
    if source.location is None:
        return scores
    located = np.asarray([target.location is not None for target in targets], dtype=bool)
    if not located.any():
        return scores
    lat, lon = np.radians(source.location)
    other_lat, other_lon = np.radians([target.location for target in targets if target.location]).T
    trig = np.sin((other_lat - lat) / 2) ** 2 + (
        np.cos(lat) * np.cos(other_lat) * np.sin((other_lon - lon) / 2) ** 2
    )
    distances = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(trig, 0, 1)))
    proximity = np.exp(-distances / PROTOCOL["geo_similarity_distance_scale_km"])
    weight = PROTOCOL["geo_name_weight"]
    scores[located] = weight * scores[located] + (1 - weight) * proximity
    return scores


def candidate_edges(records, dataset, block_size=128):
    """Sparse, blocked exact cosine top-k union, with geography where observed."""
    similarities = TfidfVectorizer(
        analyzer="char_wb", ngram_range=tuple(PROTOCOL["ngram_range"]), sublinear_tf=True
    ).fit_transform([item.text for item in records])
    threshold = PROTOCOL["minimum_edge_similarity"]
    limit = PROTOCOL["neighbors_per_record"]
    sources = np.asarray([record.source for record in records])
    edges = {}
    for start in range(0, len(records), block_size):
        matrix = (similarities[start:start + block_size] @ similarities.T).tocsr()
        for local_index in range(matrix.shape[0]):
            row = start + local_index
            values = matrix.getrow(local_index)
            candidate_mask = values.indices != row
            if dataset == "settlements":
                candidate_mask &= sources[values.indices] != sources[row]
                # Even perfect coordinates cannot lift a weaker name above the threshold.
                weight = PROTOCOL["geo_name_weight"]
                candidate_mask &= values.data >= (threshold - (1 - weight)) / weight
            indices, scores = values.indices[candidate_mask], values.data[candidate_mask]
            if dataset == "settlements":
                scores = geo_scores(scores, records[row], [records[i] for i in indices])
            scores = np.clip(np.round(scores, 8), 0, 1)
            order = np.lexsort((indices, -scores))
            for index in order[:limit]:
                if scores[index] < threshold:
                    break
                neighbor = int(indices[index])
                endpoint = (min(row, neighbor), max(row, neighbor))
                score = float(scores[index])
                previous = edges.setdefault(endpoint, score)
                if previous != score:
                    raise RuntimeError("Asymmetric affinity after score quantization")
    return sorted(edges.items())


def pair_ceiling(groups, gold):
    matches = sum(
        math.comb(count, 2)
        for group in groups
        for count in Counter(gold[item] for item in group).values()
    )
    possible = sum(math.comb(count, 2) for count in Counter(gold.values()).values())
    return {"accessible_gold_pairs": matches, "total_gold_pairs": possible,
            "recall_ceiling": matches / possible if possible else None}


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def prepare(dataset, data_dir):
    started = perf_counter()
    sources = data_dir / "downloads"
    fetch(dataset, sources)
    records = read_records(dataset, sources)
    edges = candidate_edges(records, dataset)
    if not edges:
        raise ValueError("The prespecified graph contains no candidate edges")
    ids = [anonymized_id(dataset, record.identifier) for record in records]
    destination = data_dir / dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{dataset}-", dir=data_dir) as temporary:
        staging = Path(temporary) / dataset
        graph = staging / "graph"
        graph.mkdir(parents=True)
        write_jsonl(graph / "vertices.json", (
            {"id": identifier, "data": {"srcId": row.source}} for identifier, row in zip(ids, records)
        ))
        write_jsonl(graph / "edges.json", (
            {"source": ids[a], "target": ids[b], "data": {"value": weight}}
            for (a, b), weight in edges
        ))
        # Reference is opened only after graph bytes are constructed.
        gold = read_reference(dataset, sources, records)
        write_json(staging / "reference.json", gold)
        observable_graph = nx.Graph()
        observable_graph.add_nodes_from(ids)
        observable_graph.add_edges_from((ids[a], ids[b]) for (a, b), _ in edges)
        components = list(nx.connected_components(observable_graph))
        gold_sizes = list(Counter(gold.values()).values())
        report = {
            "dataset": dataset,
            "protocol_sha256": digest(HERE / "protocol.json"),
            "graph_builder_sha256": digest(Path(__file__)),
            "graph_files": {path.name: digest(path) for path in sorted(graph.iterdir())},
            "reference_sha256": digest(staging / "reference.json"),
            "raw_inputs": PROTOCOL["datasets"][dataset]["files"],
            "graph_seconds": perf_counter() - started,
            "records": len(records),
            "sources": dict(Counter(record.source for record in records)),
            "edges": len(edges),
            "raw_components": len(components),
            "maximum_raw_component_size": max(map(len, components)),
            "gold_entities": len(gold_sizes),
            "gold_entities_of_size_three_or_more": sum(size >= 3 for size in gold_sizes),
            "maximum_gold_entity_size": max(gold_sizes),
            "raw_component_ceiling": pair_ceiling(components, gold),
        }
        write_json(staging / "preparation.json", report)
        if destination.exists():
            existing = json.loads((destination / "preparation.json").read_text())
            if any(existing[key] != value for key, value in report.items() if key != "graph_seconds"):
                raise RuntimeError(f"Preparation protocol or inputs changed for {destination}")
            if any(digest(destination / "graph" / name) != checksum
                   for name, checksum in report["graph_files"].items()):
                raise RuntimeError(f"Preserved graph has unexpected contents in {destination}")
            if digest(destination / "reference.json") != report["reference_sha256"]:
                raise RuntimeError(f"Preserved reference has unexpected contents in {destination}")
            return existing
        staging.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*PROTOCOL["datasets"], "all"), required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    targets = PROTOCOL["datasets"] if args.dataset == "all" else (args.dataset,)
    for target in targets:
        print(json.dumps(prepare(target, args.data_dir)), flush=True)


if __name__ == "__main__":
    main()
