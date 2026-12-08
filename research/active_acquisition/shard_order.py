"""Restore the shard order used by the frozen Windows benchmark runs."""
from pathlib import Path
import os
from unittest.mock import patch

from experiment import ROOT, load


class OrderedReaderOS:
    def __init__(self, orders):
        self.orders = orders

    def listdir(self, path):
        native = os.listdir(path)
        frozen = self.orders.get(Path(path).name)
        if frozen is None:
            return native
        if len(native) != len(frozen) or set(native) != set(frozen):
            raise ValueError(f"Frozen shard directory differs: {path}")
        return list(frozen)

    def __getattr__(self, key):
        return getattr(os, key)


def read_ordered(reader, job, folder, reference_root):
    records = load(reference_root/"input_order.json")
    order = records[job["input_graph"]]
    with patch.object(reader, "os", OrderedReaderOS(order)):
        return reader.read_data(str(folder), job["noise_ratio"])


def build_orders(manifest, refs):
    result = {}
    for entry in manifest["jobs"]:
        job = load(refs/entry["id"]/"baseline.json")["job"]
        path = job["input_graph"]
        if path in result:
            continue
        result[path] = {key: os.listdir(ROOT/path/key) for key in ("vertices.csv", "edges.csv")
                        if (ROOT/path/key).is_dir()}
    return result

