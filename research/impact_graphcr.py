"""Impact GraphCR: sparse, model-assisted cluster repair."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import comb, log1p, sqrt
from time import perf_counter

import networkx as nx
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def pair(u, v):
    return (u, v) if u < v else (v, u)


class Oracle:
    def __init__(self, gold_ids, budget):
        self._gold_ids = gold_ids
        self.budget = budget
        self.answers = {}
        self.counts = Counter()

    def query(self, u, v, phase):
        if u == v:
            raise ValueError("Self pairs are outside the oracle population")
        key = pair(u, v)
        if key not in self.answers:
            if len(self.answers) == self.budget:
                raise RuntimeError("Oracle budget exhausted")
            self.answers[key] = int(self._gold_ids[u] == self._gold_ids[v])
            self.counts[phase] += 1
        return self.answers[key]


def edge_features(graphs, source_of):
    edges, rows = [], []
    for graph in graphs:
        maxima = {}
        top = {}
        degrees, weighted_degrees = {}, {}
        for u, neighbors in graph.adj.items():
            maxima[u] = best = {}
            degrees[u] = log1p(len(neighbors))
            weights = [(d["sim"], v) for v, d in neighbors.items()]
            weighted_degrees[u] = log1p(sum(max(0.0, w) for w, _ in weights))
            top[u] = frozenset(v for _, v in sorted(weights, reverse=True)[:12])
            for w, v in weights:
                resource = source_of[v]
                best[resource] = max(w, best.get(resource, -float("inf")))
        density = nx.density(graph)
        bridges = {pair(u, v) for u, v in nx.bridges(graph)}
        for u, v, data in graph.edges(data=True):
            if u == v:
                continue
            w = data["sim"]
            a, b = maxima[u][source_of[v]] - w, maxima[v][source_of[u]] - w
            key = pair(u, v)
            edges.append(key)
            rows.append((w, min(a, b), max(a, b), a == 0 or b == 0,
                         a == b == 0, source_of[u] == source_of[v],
                         abs(degrees[u] - degrees[v]), min(degrees[u], degrees[v]),
                         abs(weighted_degrees[u] - weighted_degrees[v]),
                         len(top[u] & top[v]) / max(1, len(top[u] | top[v])),
                         key in bridges, density, log1p(len(graph))))
    return edges, np.asarray(rows, dtype=np.float32).reshape(-1, 13)


def draw_nonedge(graph, nodes, rng):
    for _ in range(128):
        i = int(rng.integers(len(nodes)))
        j = int(rng.integers(len(nodes) - 1))
        j += j >= i
        if not graph.has_edge(nodes[i], nodes[j]):
            return pair(nodes[i], nodes[j])
    # Exact fallback for nearly complete components, without a dense matrix.
    rank = int(rng.integers(comb(len(nodes), 2) - graph.number_of_edges()))
    for i, u in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            v = nodes[j]
            if not graph.has_edge(u, v):
                if rank == 0:
                    return pair(u, v)
                rank -= 1
    raise AssertionError("Nonedge population changed during sampling")


def fit_evidence(graphs, edges, features, oracle, rng, config):
    started = perf_counter()
    sample = rng.choice(len(edges), min(len(edges), config["observed_pilot"]),
                        replace=False)
    y = np.asarray([oracle.query(*edges[i], "observed_pilot") for i in sample])
    calibration = "constant_smoothed_rate"
    if len(set(y)) < 2:
        training_seconds = perf_counter() - started
        scoring_started = perf_counter()
        predicted = np.full(len(edges), (y.sum() + 0.5) / (len(y) + 1))
    else:
        model = RandomForestClassifier(n_estimators=config["trees"], min_samples_leaf=4,
                                       oob_score=True, random_state=config["seed"], n_jobs=1)
        model.fit(features[sample], y)
        calibration = "uncalibrated_forest"
        oob = model.oob_decision_function_
        valid = oob.sum(axis=1) > 0
        calibrator = None
        if min(np.bincount(y[valid], minlength=2)) >= 10:
            calibrator = LogisticRegression()
            calibrator.fit(oob[valid, 1:2], y[valid])
            calibration = "out_of_bag_logistic"
        training_seconds = perf_counter() - started
        scoring_started = perf_counter()
        predicted = np.empty(len(edges), dtype=np.float32)
        for start in range(0, len(edges), 16384):
            block = slice(start, start + 16384)
            probabilities = model.predict_proba(features[block])[:, 1:2]
            if calibrator is not None:
                probabilities = calibrator.predict_proba(probabilities)[:, 1:2]
            predicted[block] = probabilities.ravel()
    scoring_seconds = perf_counter() - scoring_started
    missing_started = perf_counter()
    missing = np.asarray([comb(len(g), 2) - g.number_of_edges() for g in graphs],
                         dtype=np.int64)
    missing_draws = []
    if missing.sum():
        component_ids = rng.choice(len(graphs), config["missing_pilot"],
                                   p=missing / missing.sum())
        nodes = {int(i): tuple(graphs[i]) for i in set(component_ids)}
        for i in component_ids:
            u, v = draw_nonedge(graphs[i], nodes[i], rng)
            missing_draws.append(oracle.query(u, v, "missing_pilot"))
    prior = (sum(missing_draws) + 0.5) / (len(missing_draws) + 1)
    return predicted, prior, calibration, {
        "training": training_seconds, "inference": scoring_seconds,
        "missing_pair_pilot": perf_counter() - missing_started,
    }


@dataclass(frozen=True)
class Group:
    nodes: tuple
    members: frozenset

    @classmethod
    def make(cls, nodes):
        ordered = tuple(sorted(nodes))
        return cls(ordered, frozenset(ordered))


@dataclass(frozen=True)
class Cut:
    left: Group
    right: Group
    count: int
    expected: float
    skip: str | None = None

    def draw(self, index):
        width = len(self.right.nodes)
        if self.skip is None:
            i, j = divmod(index, width)
        else:
            i, j = divmod(index, width - 1)
            # Move cuts remove the singleton from its original group.
            j += j >= bisect_left(self.right.nodes, self.skip)
        return self.left.nodes[i], self.right.nodes[j]


@dataclass(frozen=True)
class Operation:
    component: int
    kind: str
    old: tuple
    add: Cut | None = None
    remove: Cut | None = None

    @property
    def pair_delta(self):
        return (self.add.count if self.add else 0) - (self.remove.count if self.remove else 0)

    @property
    def match_delta(self):
        return (self.add.expected if self.add else 0) - (self.remove.expected if self.remove else 0)


def cut_between(graph, left, right, prior, skip=None, residual_sum=None):
    count = len(left.nodes) * (len(right.nodes) - int(skip is not None))
    if residual_sum is None:
        small, other = (left, right) if len(left.nodes) <= len(right.nodes) else (right, left)
        residual_sum = sum(d["p"] - prior for u in small.nodes if u != skip
                           for v, d in graph[u].items() if v != skip and v in other.members)
        if skip is not None:
            # The moved node belongs to the right group before removal.
            u = left.nodes[0]
            residual_sum = sum(d["p"] - prior for v, d in graph[u].items()
                               if v != skip and v in right.members)
    return Cut(left, right, count, count * prior + residual_sum, skip)


def audited_count(graph, cut, prior, oracle, rng, sample_size):
    """A uniform finite-population difference estimate for a frozen cut."""
    indices = rng.choice(cut.count, min(sample_size, cut.count), replace=False, shuffle=False)
    residual = 0.0
    for index in indices:
        u, v = cut.draw(int(index))
        evidence = graph.get_edge_data(u, v)
        probability = evidence["p"] if evidence is not None else prior
        residual += oracle.query(u, v, "repair_audit") - probability
    return cut.expected + cut.count * residual / len(indices)


def repair_operations(component, graph, groups, prior):
    group_for = {u: name for name, group in groups.items() for u in group.nodes}
    cross = defaultdict(float)
    by_node = defaultdict(dict)
    for u, v, d in graph.edges(data=True):
        a, b = group_for[u], group_for[v]
        residual = d["p"] - prior
        for node, target in ((u, b), (v, a)):
            weights = by_node[node]
            weights[target] = weights.get(target, 0.0) + residual
        if a != b:
            cross[pair(a, b)] += residual
    for (a, b), residual in cross.items():
        yield Operation(component, "merge", (a, b),
                        add=cut_between(graph, groups[a], groups[b], prior, residual_sum=residual))
    for a, group in groups.items():
        if len(group.nodes) < 2:
            continue
        # Try a coherent fragment from two confidence levels and the core graph.
        seen = set()
        subgraph = graph.subgraph(group.nodes)
        for threshold in (0.50, 0.75, None):
            view = nx.subgraph_view(subgraph, filter_edge=lambda u, v: (
                graph[u][v]["core"] if threshold is None else graph[u][v]["p"] >= threshold))
            pieces = sorted(nx.connected_components(view), key=lambda g: (-len(g), min(g)))
            if len(pieces) <= 1:
                continue
            for nodes in pieces[:2]:
                complement = group.members - nodes
                left, right = Group.make(nodes), Group.make(complement)
                signature = left.members if left.nodes[0] < right.nodes[0] else right.members
                if signature not in seen:
                    seen.add(signature)
                    yield Operation(component, "split", (a,),
                                    remove=cut_between(graph, left, right, prior))
        for u in group.nodes:
            weights = by_node[u]
            singleton = Group.make((u,))
            removed = cut_between(graph, singleton, group, prior, skip=u,
                                  residual_sum=weights.get(a, 0.0))
            # Single-record splits help when the threshold graphs remain connected.
            yield Operation(component, "split_one", (a,), remove=removed)
            choices = [(b, mass) for b, mass in weights.items() if b != a]
            if choices:
                b, mass = max(choices, key=lambda item: (
                    item[1] / len(groups[item[0]].nodes), item[0]))
                yield Operation(component, "move", (a, b),
                                add=cut_between(graph, singleton, groups[b], prior,
                                                residual_sum=mass), remove=removed)


def apply_operation(op, groups):
    for name in op.old:
        del groups[name]
    if op.kind == "merge":
        combined = Group.make(op.add.left.nodes + op.add.right.nodes)
        groups[combined.nodes[0]] = combined
    elif op.kind == "split":
        for part in (op.remove.left, op.remove.right):
            groups[part.nodes[0]] = part
    else:
        u = op.remove.skip
        remaining = Group.make(v for v in op.remove.right.nodes if v != u)
        destination = Group.make((u,) + (op.add.right.nodes if op.add else ()))
        for part in (remaining, destination):
            groups[part.nodes[0]] = part


def run_repair(graphs, source_of, oracle, config, stage=lambda name: None):
    rng = np.random.default_rng(config["seed"])
    timings = {}
    start = perf_counter()
    stage("structural_features")
    edges, features = edge_features(graphs, source_of)
    timings["features"] = perf_counter() - start
    stage("fit_and_score")
    predicted, prior, calibration, fit_timings = fit_evidence(
        graphs, edges, features, oracle, rng, config)
    timings.update(fit_timings)
    start = perf_counter()
    del edges
    index = 0
    partitions = []
    total_mass = predicted_pairs = predicted_mass = 0.0
    for graph in graphs:
        total_mass += prior * (comb(len(graph), 2) - graph.number_of_edges())
        for _, _, data in graph.edges(data=True):
            data["p"] = float(predicted[index])
            data["core"] = bool(features[index, 3])
            total_mass += data["p"]
            index += 1
        core = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v]["core"])
        groups = {min(nodes): Group.make(nodes) for nodes in nx.connected_components(core)}
        partitions.append(groups)
        membership = {u: name for name, g in groups.items() for u in g.nodes}
        graph_pairs = sum(comb(len(g.nodes), 2) for g in groups.values())
        predicted_pairs += graph_pairs
        predicted_mass += prior * graph_pairs + sum(d["p"] - prior
            for u, v, d in graph.edges(data=True) if membership[u] == membership[v])
    del features, predicted
    decisions = []
    audit_records = []
    for sweep in range(config["sweeps"]):
        stage(f"repair_sweep_{sweep + 1}")
        threshold = predicted_mass / (predicted_pairs + total_mass) if total_mass else 0.0
        candidates = []
        for component, (graph, groups) in enumerate(zip(graphs, partitions)):
            for op in repair_operations(component, graph, groups, prior):
                gain = op.match_delta - threshold * op.pair_delta
                uncertainty = 0.0
                for cut in (op.add, op.remove):
                    if cut:
                        rate = min(1.0, max(0.0, cut.expected / cut.count))
                        uncertainty += cut.count * sqrt(
                            (rate * (1 - rate) + 0.02) / min(cut.count, config["audit_sample"]))
                priority = max(0.0, 2 * uncertainty - abs(gain))
                if priority or gain > 0:
                    candidates.append((priority, gain, op))
        # Fix this sweep's audit allowance before seeing any responses.
        left = oracle.budget - len(oracle.answers)
        allowance = left if sweep == config["sweeps"] - 1 else left // (config["sweeps"] - sweep)
        audited = {}
        audit_by_id = {}
        audit_start = len(oracle.answers)
        for priority, _, op in sorted(candidates, key=lambda row: -row[0]):
            cuts = [cut for cut in (op.add, op.remove) if cut]
            cost = sum(min(cut.count, config["audit_sample"]) for cut in cuts)
            if not priority or allowance < 1:
                break
            if len(oracle.answers) - audit_start + cost > allowance:
                continue
            added = audited_count(graphs[op.component], op.add, prior, oracle, rng,
                                  config["audit_sample"]) if op.add else 0.0
            removed = audited_count(graphs[op.component], op.remove, prior, oracle, rng,
                                    config["audit_sample"]) if op.remove else 0.0
            audited[id(op)] = added - removed
            audit = {"sweep": sweep + 1, "operation": op.kind,
                     "component_anchor": min(graphs[op.component]),
                     "groups": op.old, "pair_delta": op.pair_delta,
                     "model_delta": op.match_delta, "audited_delta": added - removed,
                     "accepted": False}
            audit_records.append(audit)
            audit_by_id[id(op)] = audit
        adjusted = [(audited.get(id(op), op.match_delta) - threshold * op.pair_delta, op)
                    for _, _, op in candidates]
        used = set()
        accepted = 0
        for _, op in sorted(adjusted, key=lambda row: -row[0]):
            touched = [(op.component, name) for name in op.old]
            if any(key in used for key in touched):
                continue
            boundary = predicted_mass / (predicted_pairs + total_mass) if total_mass else 0.0
            gain = audited.get(id(op), op.match_delta) - boundary * op.pair_delta
            if gain > 1e-9:
                apply_operation(op, partitions[op.component])
                predicted_mass += op.match_delta
                predicted_pairs += op.pair_delta
                used.update(touched)
                accepted += 1
                if id(op) in audit_by_id:
                    audit_by_id[id(op)]["accepted"] = True
        decisions.append({"sweep": sweep + 1, "candidates": len(candidates),
                          "audited": len(audited), "accepted": accepted,
                          "audit_label_count": len(oracle.answers) - audit_start,
                          "boundary": threshold})
        if not accepted and not audited:
            break
    timings["repair"] = perf_counter() - start
    clusters = [g.nodes for groups in partitions for g in groups.values()]
    return clusters, {"stage_seconds": timings, "missing_pair_prior": prior,
                      "calibration": calibration, "repair_sweeps": decisions,
                      "cut_audits": audit_records}
