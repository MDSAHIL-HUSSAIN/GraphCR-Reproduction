"""Allocate verification queries among evidence sources using completed proofs."""
from collections import Counter, defaultdict, deque
from math import sqrt


def plan_queues(groups, owner, raw, candidates, pair_evidence, proven, negative, limit):
    """Prioritize distinct fragment joins using only observable pair evidence."""
    raw_best, text_best, identifier_best = {}, {}, {}
    support = defaultdict(lambda: (set(), set()))
    for p, flags in candidates.items():
        u, v = p
        a, b = sorted((owner[u], owner[v]))
        if a == b or (a, b) in negative:
            continue
        key = a, b
        if p in raw:
            row = (-raw[p], u, v)
            if key not in raw_best or row < raw_best[key]:
                raw_best[key] = row
        value = pair_evidence[p]
        if value <= 0:
            continue
        left, right = support[key]
        left.add(u if owner[u] == a else v)
        right.add(v if owner[v] == b else u)
        row = (-value, u, v)
        if key not in text_best or row < text_best[key]:
            text_best[key] = row
        if flags & 2 and (key not in identifier_best or row < identifier_best[key]):
            identifier_best[key] = row
    best_neighbors = defaultdict(list)
    for (a, b), (neg, _, _) in text_best.items():
        for u, v in ((a, b), (b, a)):
            entries = best_neighbors[u]
            entries.append((neg, v))
            entries.sort()
            del entries[2:]

    def alternative(u, v):
        return next((-neg for neg, other in best_neighbors[u] if other != v), 0.)

    queues = {"discarded": [], "corroborated": [], "text": []}
    for key in raw_best.keys() | text_best.keys():
        a, b = key
        size_a, size_b = len(groups[a]), len(groups[b])
        cost = len(proven[a] | proven[b])-1
        if cost > limit:
            # Keep these candidates at the end. Earlier proofs may make them affordable.
            deferred = True
        else:
            deferred = False
        if key in raw_best:
            neg, u, v = raw_best[key]
            queues["discarded"].append((deferred, neg, u, v))
            continue
        neg, u, v = text_best[key]
        q = -neg
        alt_a, alt_b = alternative(a, b), alternative(b, a)
        specificity = sqrt(q/(q+alt_a) * q/(q+alt_b))
        left, right = support[key]
        coverage = sqrt(len(left)/size_a * len(right)/size_b)
        evidence = q * specificity * (.5 + .5*coverage)
        corroborated = key in identifier_best or (q > alt_a and q > alt_b)
        if key in identifier_best:
            # Choose the observed identifier match as the first proof probe.
            _, u, v = identifier_best[key]
        priority = evidence**4 * size_a*size_b / max(1, cost)**2
        queues["corroborated" if corroborated else "text"].append((deferred, -priority, u, v))
    return {key: [(-neg, u, v) for _, neg, u, v in sorted(rows)] for key, rows in queues.items()}


class ProofScheduler:
    """Feed one candidate at a time to the unchanged verifier.

    A nonempty batch with only positive answers means the original verifier
    completed a proof. A skipped or zero-cost proposal provides no query
    outcome for estimating channel yield.
    """

    def __init__(self, queues, ask, adaptive=True):
        self.queues = {key: deque(rows) for key, rows in queues.items() if rows}
        self.oracle = ask
        self.adaptive = adaptive
        self.stats = defaultdict(Counter)
        self.answers = []
        self.order = []

    def answer(self, u, v):
        answer = self.oracle(u, v)
        self.answers.append(answer)
        return answer

    def candidates(self):
        while self.queues:
            def priority(source):
                stat = self.stats[source]
                if self.adaptive:
                    return (-(1+stat["paid_proofs"])/(2+stat["labels"]), stat["labels"], source)
                return (stat["labels"], source)

            source = min(self.queues, key=priority)
            queue = self.queues[source]
            row = queue.popleft()
            if not queue:
                del self.queues[source]
            self.answers.clear()
            self.order.append((source, row))
            yield row
            stat = self.stats[source]
            stat["candidates_offered"] += 1
            if self.answers:
                stat["labels"] += len(self.answers)
                stat["attempted_proofs"] += 1
                stat["paid_proofs"] += all(self.answers)
