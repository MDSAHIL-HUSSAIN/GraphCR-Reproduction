"""Sparse retrieval and one attribute-only verifier fitted to the frozen ledger."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from inputs import components, ordered

TOKEN = re.compile(r"[^\W_]+")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
FEATURES = ("title_cosine", "attribute_cosine", "title_exact", "rare_token_overlap",
            "brand_jaccard", "description_jaccard", "identifier_agreement",
            "identifier_conflict", "numeric_agreement", "track_agreement",
            "title_missing", "brand_missing", "identifier_missing", "numeric_missing")


@lru_cache(maxsize=65536)
def normalize(value):
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC", value).casefold()))


def similarity(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def identifier(raw, catalogue=False):
    value = "".join(normalize(raw).split())
    if catalogue:
        if not value.isascii() or not value.isdigit() or len(value) not in (8, 12, 13, 14):
            return ""
        checksum = sum((3 if i % 2 else 1) * int(d) for i, d in enumerate(value[::-1]))
        return value.zfill(14) if checksum % 10 == 0 else ""
    if 4 <= len(value) <= 35 and any(c.isdigit() for c in value) and any(c.isalpha() for c in value):
        return value
    return ""


def numbers(raw, family):
    digits = NUMBER.findall(raw)
    if family == "musicbrainz" and ":" in raw and len(digits) == 2:
        return (60 * float(digits[0]) + float(digits[1]),)
    return tuple(map(float, digits[:2]))


class Evidence:
    def __init__(self, data, config):
        self.data = data
        self.config = config
        self.fields = []
        for row in data["attributes"]:
            title, brand, description = (normalize(row[key][:limit])
                                         for key, limit in (("title", 320), ("brand", 120),
                                                            ("description", 480)))
            self.fields.append((title, frozenset(title.split()), frozenset(brand.split()),
                                frozenset(description.split()),
                                (identifier(row["model"]), identifier(row["catalogue"], catalogue=True)),
                                numbers(row["numeric"][:100], data["family"]),
                                numbers(row.get("track", ""), data["family"]),
                                f"{title} {brand} {description[:160]}"))
        self.frequencies = Counter(token for row in self.fields for token in row[1])
        self.title = self.tfidf([row[0] for row in self.fields])
        self.attributes = self.tfidf([row[7] for row in self.fields])

    def tfidf(self, texts):
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=2,
                               max_df=self.config["max_ngram_df"], dtype=np.float32).fit_transform(texts)

    def discover(self):
        filtered = np.asarray(self.data["filtered"])
        candidates = {pair: 4 for pair in self.data["discarded"]}
        matrix = self.attributes
        transpose = matrix.T.tocsr()
        for start in range(0, len(filtered), 96):
            scores = (matrix[start:start+96] @ transpose).tocsr()
            for offset in range(scores.shape[0]):
                u = start + offset
                lo, hi = scores.indptr[offset:offset+2]
                v = scores.indices[lo:hi]
                keep = filtered[v] != filtered[u]
                dest, sim = v[keep], scores.data[lo:hi][keep]
                order = np.lexsort((dest, -sim))[:self.config["top_k"]]
                for target in dest[order]:
                    pair = ordered(u, int(target))
                    candidates[pair] = candidates.get(pair, 0) | 1
        blocks = defaultdict(list)
        for u, row in enumerate(self.fields):
            for slot, key in enumerate(row[4]):
                if key:
                    blocks[slot, key].append(u)
        for block in blocks.values():
            if len(block) > self.config["max_identifier_block"]:
                continue
            for u, v in combinations(block, 2):
                if filtered[u] != filtered[v]:
                    candidates[u, v] = candidates.get((u, v), 0) | 2
        return candidates

    def features(self, pairs):
        u, v = pairs.T
        title = np.asarray(self.title[u].multiply(self.title[v]).sum(axis=1)).ravel()
        context = np.asarray(self.attributes[u].multiply(self.attributes[v]).sum(axis=1)).ravel()
        result = np.empty((len(pairs), len(FEATURES)), dtype=np.float32)
        result[:, 0], result[:, 1] = title, context
        for i, (a, b) in enumerate(pairs):
            x, y = self.fields[a], self.fields[b]
            rare = max((1.0 / np.sqrt(self.frequencies[t]) for t in x[1] & y[1]), default=0.0)
            agreements = [s == t for s, t in zip(x[4], y[4]) if s and t]
            result[i, 2:] = (
                bool(x[0]) and x[0] == y[0], rare, similarity(x[2], y[2]), similarity(x[3], y[3]),
                any(agreements), bool(agreements) and not any(agreements),
                np.exp(-min((abs(s-t) / max(1, abs(s), abs(t)) for s, t in product(x[5], y[5])),
                            default=np.inf) * 10),
                bool(x[6] and y[6]) and x[6] == y[6], not (x[0] and y[0]),
                not (x[2] and y[2]), not agreements, not (x[5] and y[5]),
            )
        return result

    def train(self):
        ledger = self.data["ledger"]
        pairs = np.asarray(sorted(ledger), dtype=np.int32)
        labels = np.asarray([ledger[tuple(pair)] for pair in pairs], dtype=np.int8)
        features = self.features(pairs)
        cv_groups = np.asarray(components(len(self.fields), ledger))[pairs[:, 0]]
        counts = np.bincount(labels, minlength=2)
        report = {"labels": len(labels), "positive": int(counts[1]), "groups": len(set(cv_groups))}
        if min(counts) < self.config["min_label_class"]:
            raise ValueError(f"Insufficient purchased labels per class: {counts}")
        model = LogisticRegression(C=self.config["verifier_c"], max_iter=500, random_state=31)
        split = StratifiedGroupKFold(5, shuffle=True, random_state=31)
        folds = list(split.split(features, labels, cv_groups))
        if all(len(set(labels[a])) == 2 and len(b) for a, b in folds):
            estimates = cross_val_predict(model, features, labels, cv=folds, method="predict_proba")[:, 1]
            report.update(cv_ap=float(average_precision_score(labels, estimates)),
                          cv_ap_lift=float(average_precision_score(labels, estimates) - labels.mean()),
                          cv_brier=float(brier_score_loss(labels, estimates)))
        else:
            report.update(cv_ap=None, cv_ap_lift=None, cv_brier=None)
        model.fit(features, labels)
        return model, pairs, features, labels, report

