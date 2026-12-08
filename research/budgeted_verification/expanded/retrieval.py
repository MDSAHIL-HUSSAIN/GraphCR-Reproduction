"""Gold-free candidate discovery and ranking for the unchanged oracle verifier."""
from collections import defaultdict
from itertools import combinations
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from verification import Components, pair

TEXT, IDENTIFIER, RAW, PROFILE = 1, 2, 4, 8
TOP_K, MAX_BLOCK, REP_COUNT = 16, 64, 3
TOKEN = re.compile(r"[^\W_]+")


def text(value):
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC", str(value or "")).casefold()))


def project(properties, schema):
    by_name = defaultdict(set)
    allowed = {text(alias) for aliases in schema.values() for alias in aliases}
    for key, value in properties.items():
        if text(key) in allowed and text(value):
            by_name[text(key)].add(text(value))
    fields = {}
    for key, aliases in schema.items():
        names = dict.fromkeys(map(text, aliases))
        fields[key] = tuple(sorted({value for name in names for value in by_name.get(name, ())}))
    return fields


def record_vectors(rows):
    strings, identifiers = [], []
    for row in rows:
        fields = []
        keys = set()
        for field, values in row.items():
            for value in values:
                if field in ("model", "catalogue"):
                    token = "".join(value.split())
                    if 4 <= len(token) <= 35 and any(x.isdigit() for x in token):
                        keys.add((field, token))
                # Field tags precede individual tokens for structured comparisons.
                if field in ("numeric", "track", "model", "catalogue"):
                    fields.append(" ".join(field + x for x in value.split())[:100])
                else:
                    fields.append(value[:320 if field == "title" else 160])
        strings.append(" ".join(fields))
        identifiers.append(keys)
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=2,
                              max_df=.5, dtype=np.float32).fit_transform(strings)
    return vectors, identifiers


def cosine(vectors, left, right):
    return np.asarray(vectors[left].multiply(vectors[right]).sum(axis=1)).ravel()


def fragment_bank(vectors, identifiers, groups, filtered, raw_pairs):
    owner = np.empty(vectors.shape[0], dtype=np.int32)
    for i, members in enumerate(groups):
        owner[members] = i
    assignment = csr_matrix((np.ones(len(owner), np.float32), (owner, np.arange(len(owner)))),
                            shape=(len(groups), len(owner)))
    profiles = normalize(assignment @ vectors, copy=False)
    record_to_center = np.empty(len(owner), dtype=np.float32)
    for start in range(0, len(owner), 1024):
        ids = np.arange(start, min(start+1024, len(owner)))
        record_to_center[ids] = np.asarray(vectors[ids].multiply(profiles[owner[ids]]).sum(axis=1)).ravel()
    reps = [sorted(g, key=lambda u: (-record_to_center[u], u))[:REP_COUNT] for g in groups]
    scope = np.asarray([filtered[g[0]] for g in groups])
    transpose = profiles.T.tocsr()
    edges = {}
    for start in range(0, len(groups), 64):
        scores = (profiles[start:start+64] @ transpose).tocsr()
        for i in range(scores.shape[0]):
            a = start+i
            lo, hi = scores.indptr[i:i+2]
            b = scores.indices[lo:hi]
            keep = scope[b] != scope[a]
            dest, sim = b[keep], scores.data[lo:hi][keep]
            for j in np.lexsort((dest, -sim))[:TOP_K]:
                edge = pair(a, int(dest[j]))
                edges[edge] = max(edges.get(edge, 0.), float(sim[j]))
    bank = dict.fromkeys(raw_pairs, RAW)
    profile_scores = {}
    pairs = sorted(edges)
    for start in range(0, len(pairs), 128):
        reps_pairs = [(a, b, u, v) for a, b in pairs[start:start+128] for u in reps[a] for v in reps[b]]
        if not reps_pairs:
            continue
        rr = np.asarray(reps_pairs)
        similarities = cosine(vectors, rr[:, 2], rr[:, 3])
        best = {}
        for (a, b, u, v), s in zip(reps_pairs, similarities):
            p = pair(u, v)
            rank = (-float(s), p)
            if (a, b) not in best or rank < best[a, b]:
                best[a, b] = rank
        for edge, (_, p) in best.items():
            bank[p] = bank.get(p, 0) | PROFILE
            profile_scores[p] = edges[edge]
    blocks = defaultdict(list)
    for u, keys in enumerate(identifiers):
        for key in keys:
            blocks[key].append(u)
    for members in blocks.values():
        if len(members) <= MAX_BLOCK:
            for u, v in combinations(members, 2):
                if filtered[u] != filtered[v]:
                    bank[u, v] = bank.get((u, v), 0) | IDENTIFIER
    return bank, profile_scores


def ranked(bank, profile, raw_pairs, vectors, groups, owner, training, max_cost):
    """Rank by observable strength times implied exposure per estimated proof query."""
    positives = Components(range(len(owner)))
    for (u, v), y in training.items():
        if y:
            positives.join(u, v)
    proofs = [{positives.find(u) for u in group} for group in groups]
    known_negative = {pair(owner[u], owner[v]) for (u, v), y in training.items() if not y}
    count, best = defaultdict(int), {}
    pairs = sorted(bank)
    for start in range(0, len(pairs), 2048):
        block = pairs[start:start+2048]
        uu, vv = np.asarray(block).T
        similarities = cosine(vectors, uu, vv)
        for (u, v), cosine_score in zip(block, similarities):
            a, b = pair(owner[u], owner[v])
            if (a, b) in known_negative:
                continue
            count[a, b] += 1
            evidence = max(float(cosine_score), profile.get((u, v), 0.),
                           raw_pairs.get((u, v), 0.), .95 if bank[u, v] & IDENTIFIER else 0.)
            entry = (-min(evidence, 1.), u, v)
            previous = best.get((a, b))
            if previous is None or entry < previous:
                best[a, b] = entry
    ordered = []
    for (a, b), (neg, u, v) in best.items():
        cost = len(proofs[a] | proofs[b])-1
        exposure = len(groups[a])*len(groups[b])
        # Support counts distinct pairs and cannot exceed the cross-product.
        support = .5 + .5*count[a, b]/exposure
        priority = (-neg)**4 * support * exposure / max(1, cost)
        ordered.append((cost > max_cost, -priority, u, v))
    return [(-p, u, v) for _, p, u, v in sorted(ordered)]
