"""Measure vendor counterfactual repair cost without fitting or buying labels."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

from experiment import load, save
from graphCR.data.cluster import Cluster
from graphCR.data.entity import Entity
from graphCR.feature_generation.constant import FEATURE_VECTOR
import networkx as nx
import numpy as np
from selector import ProvisionalRepair


class BenchVotes:
    def predict(self, features):
        return (np.random.default_rng(31).random(len(features)) < .75).astype(int)


def benchmark(reference):
    rows = {}
    manifest = load(reference/"manifest.json")
    for job in manifest["jobs"]:
        if job["seed"] != 41:
            continue
        path = reference/job["id"]/"filtered.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            components = sorted((json.loads(line) for line in stream), key=lambda r: len(r["nodes"]))
        sample = [components[int(x)] for x in np.linspace(0,len(components)-1,8)]
        started = perf_counter()
        elapsed = []
        for row in sample:
            graph = nx.Graph()
            graph.add_nodes_from(u for u,_ in row["nodes"])
            graph.add_edges_from((u,v,{FEATURE_VECTOR: vector}) for u,v,vector in row["edges"])
            cluster = Cluster([Entity(u, "benchmark", properties={}) for u in graph])
            repair = ProvisionalRepair(graph, cluster, [BenchVotes()])
            edge = graph.number_of_edges()//2
            t0 = perf_counter()
            repair.impact(edge)
            elapsed.append(perf_counter()-t0)
        rows[job["id"].rsplit("_",1)[0]] = dict(sample_seconds=perf_counter()-started,
             sample_seconds_per_counterfactual=float(np.mean(elapsed)), max_seconds=max(elapsed),
             sampled_components=len(sample), maximum_sample_nodes=max(len(r["nodes"]) for r in sample),
             evidence="Synthetic hard predictions on frozen full-graph components")
        print(job["id"], rows[job["id"].rsplit("_",1)[0]], flush=True)
    if len(rows) != 13:
        raise ValueError("Incomplete overhead benchmark")
    save(reference/"benchmark.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    benchmark(parser.parse_args().references)

