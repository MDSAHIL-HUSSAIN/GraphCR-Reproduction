"""GraphCR-anchored refinement. This module receives only observed scores and bought labels."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import lgamma

import numpy as np


def canonical(labels):
    ids = {}
    return tuple(ids.setdefault(label, len(ids)) for label in labels)


def pair_count(labels):
    return sum(n * (n - 1) // 2 for n in Counter(labels).values())


def intersection_count(left, right):
    return pair_count(zip(left, right))


def paired_gain(predicted, current_tp, true_pairs, pair_delta, tp_delta):
    """Compare two decisions on the same latent truth samples."""
    before = predicted + true_pairs
    after = before + pair_delta
    baseline = np.divide(2 * current_tp, before, out=np.zeros_like(before, dtype=float),
                         where=before > 0)
    refined = np.divide(2 * (current_tp + tp_delta), after,
                        out=np.zeros_like(after, dtype=float), where=after > 0)
    return refined - baseline


@dataclass(frozen=True)
class EvidenceModel:
    center: float
    strength: float
    size_penalty: float


DEFAULT_MODELS = (
    EvidenceModel(0.48, 0.85, 0.04),
    EvidenceModel(0.50, 1.00, 0.08),
    EvidenceModel(0.52, 1.15, 0.12),
)


@dataclass(frozen=True)
class Region:
    nodes: tuple
    incumbent: tuple
    edges: tuple        # (local u, local v, P(match))
    labels: tuple       # (local u, local v, oracle answer)


def constrained_blocks(region):
    parent = list(range(len(region.nodes)))

    def root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for u, v, answer in region.labels:
        if answer == 1:
            a, b = root(u), root(v)
            parent[max(a, b)] = min(a, b)
    block_for = canonical(root(u) for u in range(len(parent)))
    forbidden = [set() for _ in range(max(block_for) + 1)]
    for u, v, answer in region.labels:
        if answer == 0:
            a, b = block_for[u], block_for[v]
            if a == b:
                raise ValueError("Oracle ledger contains inconsistent constraints")
            forbidden[a].add(b)
            forbidden[b].add(a)
    return block_for, forbidden


def exact_partitions(forbidden, labels=(), groups=()):
    """Enumerate feasible equivalence relations for small must-link block sets."""
    node = len(labels)
    if node == len(forbidden):
        yield labels
        return
    for i, group in enumerate(groups):
        if forbidden[node].isdisjoint(group):
            yield from exact_partitions(forbidden, labels + (i,),
                                        groups[:i] + (group | {node},) + groups[i + 1:])
    yield from exact_partitions(forbidden, labels + (len(groups),), groups + ({node},))


def signed_edges(region, model):
    degree = Counter(node for u, v, _ in region.edges for node in (u, v))
    queried = {tuple(sorted((u, v))) for u, v, _ in region.labels}
    center = np.log(model.center / (1 - model.center))
    result = []
    for u, v, p in region.edges:
        if tuple(sorted((u, v))) in queried:
            continue
        p = min(0.99, max(0.01, p))
        # Temper repeated incident evidence without creating any score for absent edges.
        scale = model.strength / (max(degree[u], degree[v], 1) ** 0.25)
        result.append((u, v, float(scale * np.clip(np.log(p / (1-p)) - center, -4, 4))))
    return result


def constrained_start(incumbent, block_for, forbidden):
    block_membership = {}
    groups = defaultdict(set)
    for node, block in enumerate(block_for):
        if block not in block_membership:
            target = incumbent[node]
            if not forbidden[block].isdisjoint(groups[target]):
                target = -block - 1
            block_membership[block] = target
            groups[target].add(block)
    return canonical(block_membership[i] for i in range(len(block_membership)))


def optimize_blocks(start, sizes, forbidden, observed, penalty, rng, passes):
    """Signed partition search from multiple starts with sparse local updates."""
    labels = list(start)
    members = defaultdict(set)
    mass = Counter()
    for u, group in enumerate(labels):
        members[group].add(u)
        mass[group] += sizes[u]
    fresh = max(labels) + 1
    for _ in range(passes):
        changed = False
        for u in rng.permutation(len(labels)):
            u = int(u)
            old = labels[u]
            links = defaultdict(float)
            for v, weight in observed[u].items():
                links[labels[v]] += weight
            size = sizes[u]
            remove_cost = lgamma(mass[old] + 1) - lgamma(mass[old] - size + 1)
            best_gain, target = 1e-10, old
            for new in sorted(set(links) | {fresh}):
                if new == old or not forbidden[u].isdisjoint(members.get(new, ())):
                    continue
                added_cost = lgamma(mass[new] + size + 1) - lgamma(mass[new] + 1)
                gain = links[new] - links[old] - penalty * (added_cost - remove_cost)
                if gain > best_gain:
                    best_gain, target = gain, new
            if target != old:
                members[old].remove(u)
                mass[old] -= size
                members[target].add(u)
                mass[target] += size
                labels[u] = target
                fresh += target == fresh
                changed = True
        if not changed:
            break
    return canonical(labels)


def connected_parts(partition, neighbors):
    """Split clusters without an observed path inside the cluster."""
    result = [-1] * len(partition)
    for u, label in enumerate(partition):
        if result[u] != -1:
            continue
        stack = [u]
        result[u] = u
        while stack:
            v = stack.pop()
            for w in neighbors[v]:
                if result[w] == -1 and partition[w] == label:
                    result[w] = u
                    stack.append(w)
    return canonical(result)


def make_bank(region, models, rng, exact_limit, restarts):
    block_for, forbidden = constrained_blocks(region)
    n_blocks = len(forbidden)
    sizes = Counter(block_for)
    incumbent = constrained_start(region.incumbent, block_for, forbidden)
    signed = [signed_edges(region, model) for model in models]
    if n_blocks <= exact_limit:
        bank = set(exact_partitions(forbidden))
    else:
        singleton = tuple(range(n_blocks))
        bank = {incumbent, singleton}
        for model, edges in zip(models, signed):
            for i in range(restarts):
                observed = [defaultdict(float) for _ in forbidden]
                for u, v, weight in edges:
                    a, b = block_for[u], block_for[v]
                    if a != b:
                        # Deterministic first restart and reproducible signed perturbations.
                        value = weight if i == 0 else weight + rng.normal(0, 0.20)
                        observed[a][b] += value
                        observed[b][a] += value
                for start in (singleton, incumbent):
                    bank.add(optimize_blocks(start, sizes, forbidden, observed,
                                             model.size_penalty, rng, passes=8))
    neighbors = [set() for _ in forbidden]
    for u, v, _ in region.edges + region.labels:
        a, b = block_for[u], block_for[v]
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
    alternatives = tuple(sorted({tuple(part[b] for b in block_for)
                                 for part in (connected_parts(p, neighbors) for p in bank)}))
    weights = []
    penalties = [sum(lgamma(n + 1) for n in Counter(part).values()) for part in alternatives]
    for model, edges in zip(models, signed):
        scores = np.asarray([
            sum(w for u, v, w in edges if part[u] == part[v]) - model.size_penalty * size_cost
            for part, size_cost in zip(alternatives, penalties)
        ])
        weights.append(np.exp(scores - scores.max()))
        weights[-1] /= weights[-1].sum()
    return alternatives, weights


def is_disputed(region, models):
    for u, v, answer in region.labels:
        if (region.incumbent[u] == region.incumbent[v]) != bool(answer):
            return True
    low = min(model.center for model in models)
    high = max(model.center for model in models)
    for u, v, p in region.edges:
        together = region.incumbent[u] == region.incumbent[v]
        if (together and p < low) or (not together and p > high):
            return True
    return False


def refine(regions, seed, *, models=DEFAULT_MODELS, draws=96, exact_limit=5,
           restarts=3, sweeps=2, minimum_gain=1e-6, criterion="robust"):
    """Re-evaluate provisional replacements using dataset-wide F1 counts.

    The tuple of supported truth draws is shared by all decisions and both arms.
    Every region contributes to the pooled denominator, even if screened out.
    """
    if (not models or min(draws, exact_limit, restarts, sweeps) <= 0 or minimum_gain < 0
            or criterion not in {"robust", "single"}):
        raise ValueError("Invalid refinement settings")
    if any(not 0 < m.center < 1 or m.strength <= 0 or m.size_penalty < 0 for m in models):
        raise ValueError("Invalid evidence model")
    regions = tuple(regions)
    rng = np.random.default_rng(seed)
    shape = len(models), draws
    true_pairs = np.zeros(shape, dtype=np.int64)
    current_tp = np.zeros(shape, dtype=np.int64)
    predicted = 0
    local = []
    for region in regions:
        if not region.nodes or len(region.nodes) != len(region.incumbent):
            raise ValueError("Invalid region membership")
        initial_pairs = pair_count(region.incumbent)
        predicted += initial_pairs
        if len(region.nodes) == 1:
            continue
        alternatives, weights = make_bank(region, models, rng, exact_limit, restarts)
        truths = np.asarray([rng.choice(len(alternatives), draws, p=w) for w in weights])
        truth_counts = np.asarray([pair_count(part) for part in alternatives])
        before = np.asarray([intersection_count(region.incumbent, truth) for truth in alternatives])
        true_pairs += truth_counts[truths]
        current_tp += before[truths]
        baseline_idx = alternatives.index(region.incumbent) if region.incumbent in alternatives else None
        ambiguous_structure = baseline_idx is None or any(w[baseline_idx] < 0.80 for w in weights)
        if (len(alternatives) > 1 or baseline_idx is None) and (
                ambiguous_structure or is_disputed(region, models)):
            local.append((region, alternatives, truths))

    chosen = {region.nodes: region.incumbent for region in regions}
    history = []
    for sweep in range(sweeps):
        edits = 0
        # Largest potentially affected pair sets first, with deterministic tie-breaking.
        for region, alternatives, truths in sorted(local, key=lambda item: (
                -len(item[0].nodes), item[0].nodes)):
            current = chosen[region.nodes]
            current_pairs = pair_count(current)
            current_intersections = np.asarray([intersection_count(current, z) for z in alternatives])
            best, best_bound = None, minimum_gain
            # Include original GraphCR as a candidate again after any earlier replacement.
            for candidate in set(alternatives + (region.incumbent,)) - {current}:
                delta_pairs = pair_count(candidate) - current_pairs
                delta_tp = (np.asarray([intersection_count(candidate, z) for z in alternatives])
                            - current_intersections)[truths]
                gain = paired_gain(predicted, current_tp, true_pairs, delta_pairs, delta_tp).mean(axis=1)
                lower = float(gain.min() if criterion == "robust" else gain[len(models) // 2])
                if lower > best_bound or (best is not None and lower == best_bound and candidate < best[0]):
                    best, best_bound = (candidate, delta_pairs, delta_tp, gain), lower
            if best is not None:
                candidate, delta_pairs, delta_tp, gain = best
                chosen[region.nodes] = candidate
                current_tp += delta_tp
                predicted += delta_pairs
                edits += 1
                history.append({"sweep": sweep + 1, "region": region.nodes[0],
                                "records": len(region.nodes), "bank_size": len(alternatives),
                                "added_minus_removed_pairs": delta_pairs,
                                "model_gains": gain.tolist(), "decision_gain": best_bound,
                                "clusters_before": len(set(current)),
                                "clusters_after": len(set(candidate))})
        if edits == 0:
            break
    refined = []
    for region in regions:
        groups = defaultdict(list)
        for node, cluster in zip(region.nodes, chosen[region.nodes]):
            groups[cluster].append(node)
        refined.extend(tuple(group) for group in groups.values())
    return refined, {"criterion": criterion, "regions": len(regions),
                     "disputed_regions": len(local), "edits": history}
