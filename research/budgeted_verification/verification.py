"""Verify discarded-edge joins using only budgeted pair answers."""
from math import isfinite


def pair(u, v):
    return (u, v) if u < v else (v, u)


class Components:
    def __init__(self, records):
        self.parents = dict.fromkeys(records)

    def find(self, record):
        parent = self.parents[record]
        if parent is None:
            return record
        root = record
        while self.parents[root] is not None:
            root = self.parents[root]
        self.parents[record] = root
        return root

    def join(self, u, v):
        a, b = pair(self.find(u), self.find(v))
        if a != b:
            self.parents[b] = a
        return a


def index_partition(partition, records):
    owner = {}
    for i, group in enumerate(partition):
        if not group:
            raise ValueError("Empty group")
        for u in group:
            if u in owner:
                raise ValueError("Overlapping groups")
            owner[u] = i
    if owner.keys() != set(records):
        raise ValueError("Partition does not cover the input records")
    return owner


def discover(graphs, filtered, partition):
    """Rank a static bank by the strongest discarded edge per V1 fragment pair."""
    owner = index_partition(partition, filtered)
    if any(len({filtered[u] for u in group}) != 1 for group in partition):
        raise ValueError("V1 group crosses a filtered-component boundary")
    bank = {}
    for graph in graphs:
        for u, v, attrs in graph.edges(data=True):
            if filtered[u] == filtered[v]:
                continue
            score = float(attrs["sim"])
            if not isfinite(score):
                raise ValueError("Non-finite raw similarity")
            key = pair(owner[u], owner[v])
            candidate = (-score, *pair(u, v))
            if key not in bank or candidate < bank[key]:
                bank[key] = candidate
    return [(-neg, u, v) for neg, u, v in sorted(bank.values())]


def verify(partition, bank, training_answers, ask, budget, max_queries_per_join):
    groups = {i: tuple(sorted(group)) for i, group in enumerate(partition)}
    owner = index_partition(partition, (u for group in partition for u in group))
    positive = Components(owner)
    negative = {}
    answers = {}
    for (u, v), label in training_answers.items():
        if u == v or u not in owner or v not in owner or label not in (0, 1):
            raise ValueError("Malformed training ledger")
        if pair(u, v) in answers:
            raise ValueError("Duplicate training pair")
        answers[pair(u, v)] = label
        if label:
            positive.join(u, v)
        else:
            negative.setdefault(u, set()).add(v)
            negative.setdefault(v, set()).add(u)
    acquired, trace = [], []
    seen = set()
    for score, u, v in bank:
        a, b = owner[u], owner[v]
        key = pair(a, b)
        if a == b or key in seen:
            continue
        seen.add(key)
        left, right = groups[a], groups[b]
        roots = {positive.find(x) for x in (*left, *right)}
        needed = len(roots) - 1
        event = dict(edge=[u, v], similarity=score, fragment_sizes=[len(left), len(right)],
                     exposure=len(left)*len(right), queries_required=needed, new_queries=0)
        trace.append(event)
        if any(owner[y] == b for x in left for y in negative.get(x, ())):
            event["outcome"] = "known_nonmatch"
            continue
        if needed > max_queries_per_join or needed > budget - len(acquired):
            event["outcome"] = ("join_query_limit" if needed > max_queries_per_join else "total_query_limit")
            continue
        # A bipartite spanning star begins with the retrieved edge. Skip
        # pairs already implied by the positive oracle closure.
        probes = [(u, v), *((x, v) for x in left if x != u),
                  *((u, y) for y in right if y != v)]
        for x, y in probes:
            if positive.find(x) == positive.find(y):
                continue
            key_pair = pair(x, y)
            if key_pair in answers or event["new_queries"] >= needed:
                raise ValueError("Oracle closure or budget invariant violated")
            label = ask(*key_pair)
            if label not in (0, 1):
                raise ValueError("Oracle returned a non-binary label")
            answers[key_pair] = label
            acquired.append([*key_pair, int(label)])
            event["new_queries"] += 1
            if not label:
                negative.setdefault(x, set()).add(y)
                negative.setdefault(y, set()).add(x)
                event["outcome"] = "queried_nonmatch"
                break
            positive.join(x, y)
        else:
            if len({positive.find(x) for x in (*left, *right)}) != 1:
                raise ValueError("Join lacks a complete positive proof")
            event["outcome"] = "accepted"
            # New IDs make failed proposal deduplication specific to memberships.
            k = len(partition) + len(trace)
            event["clusters_before"] = [a, b]
            event["cluster_after"] = k
            groups[k] = groups.pop(a) + groups.pop(b)
            owner.update((x, k) for x in groups[k])
    if any(positive.find(u) == positive.find(v)
           for u, neighbors in negative.items() for v in neighbors):
        raise ValueError("Oracle answers contradict positive transitivity")
    return sorted(tuple(sorted(group)) for group in groups.values()), acquired, trace
