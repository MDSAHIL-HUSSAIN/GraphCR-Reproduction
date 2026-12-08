"""Deterministic agglomeration on a static bank of fragment evidence."""
from collections import Counter
from dataclasses import dataclass
import heapq
from math import comb

ARMS = ("average", "consistent_average", "signed", "f1")


@dataclass(frozen=True)
class Link:
    mass: float
    verified: int
    floor: float

    def combine(self, other):
        return Link(self.mass + other.mass, self.verified + other.verified,
                    min(self.floor, other.floor))


UNKNOWN = Link(0.0, 0, 0.0)


def recover(sizes, bank, forbidden, arm, config, record_decision):
    """Missing implied relationships have zero evidence and contribution to L."""
    n = len(sizes)
    groups = {i: (i,) for i in range(n)}
    size = dict(enumerate(sizes))
    added = dict.fromkeys(groups, 0)
    adjacency = {i: {} for i in groups}
    vetoes = {i: set() for i in groups}
    for a, b in forbidden:
        vetoes[a].add(b)
        vetoes[b].add(a)
    for (a, b), link in bank.items():
        adjacency[a][b] = adjacency[b][a] = link

    predicted = sum(comb(s, 2) for s in sizes)
    queue = []
    counts = Counter()
    history = []

    def priority(mass, exposure):
        signed = 2 * mass - exposure
        if arm in ("average", "consistent_average"):
            return mass / exposure
        return signed if arm == "signed" else signed / (2 * predicted + exposure)

    def offer(a, b):
        a, b = sorted((a, b))
        link = adjacency[a][b]
        exposure = size[a] * size[b]
        if b in vetoes[a]:
            reason = "known_nonmatch"
        elif added[a] + added[b] + exposure > config["max_group_added_pairs"]:
            reason = "pair_exposure_budget"
        elif arm != "average" and link.floor <= config["tau"]:
            reason = "incomplete_evidence" if link.verified < exposure else "fragment_consistency"
        elif 2 * link.mass <= exposure:
            reason = "nonpositive_signed_gain"
        else:
            heapq.heappush(queue, (-priority(link.mass, exposure), a, b))
            return
        counts[reason] += 1
        record_decision((a, b, reason, exposure, link.mass, link.verified, link.floor, predicted))

    for a, b in sorted(bank):
        offer(a, b)
    while queue:
        negative_bound, a, b = heapq.heappop(queue)
        if a not in groups or b not in groups:
            counts["superseded"] += 1
            continue
        link = adjacency[a][b]
        exposure = size[a] * size[b]
        score = priority(link.mass, exposure)
        # Old utility is an upper bound as P grows. Reinsert and compare
        # against every remaining upper bound, including deterministic ties.
        if -negative_bound != score:
            heapq.heappush(queue, (-score, a, b))
            continue

        new = n + len(history)
        event = {"left": a, "right": b, "new": new, "pairs": exposure,
                 "score": score, "mass": link.mass, "verified": link.verified,
                 "consistency": link.floor, "predicted_before": predicted}
        history.append(event)
        record_decision((a, b, "accepted", exposure, link.mass, link.verified, link.floor, predicted))
        predicted += exposure
        groups[new] = groups.pop(a) + groups.pop(b)
        size[new] = size.pop(a) + size.pop(b)
        added[new] = added.pop(a) + added.pop(b) + exposure

        adj_a, adj_b = adjacency.pop(a), adjacency.pop(b)
        adjacency[new] = {}
        for c in sorted((adj_a.keys() | adj_b.keys()) - {a, b}):
            merged_link = adj_a.get(c, UNKNOWN).combine(adj_b.get(c, UNKNOWN))
            adjacency[c].pop(a, None)
            adjacency[c].pop(b, None)
            adjacency[c][new] = adjacency[new][c] = merged_link

        vetoes[new] = (vetoes.pop(a) | vetoes.pop(b)) - {a, b}
        for c in vetoes[new]:
            vetoes[c].discard(a)
            vetoes[c].discard(b)
            vetoes[c].add(new)
        for c in adjacency[new]:
            offer(c, new)
    return sorted(groups.values()), history, dict(counts)

