"""Dataset-independent source projection, sparse retrieval, and pair scoring."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import re
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KDTree

from evidence import identifier, normalize, similarity
from inputs import components, ordered, vertices

ALIASES = {
    "title": ("title", "<page title>", "name"),
    "description": ("description", "short description", "product description"),
    "creator": ("artist", "brand", "brand name", "manufacturer"),
    "context": ("album", "category", "sub-category", "camera type", "product type"),
    "model": ("model", "model id", "model number"),
    "part": ("part number", "manufacturer part number", "mpn"),
    "barcode": ("ean", "upc", "gtin"),
    "capacity": ("capacity", "storage capacity", "hard drive capacity"),
    "speed": ("spindle speed",),
    "pixels": ("effective pixels", "effective megapixels", "megapixel", "megapixels"),
    "duration": ("length", "duration"),
    "ordinal": ("number", "track number"),
}
TEXT = ("title", "creator", "description", "context")
IDS = ("model", "part", "barcode")
MEASURE = {
    "capacity": ({"tb": 1000, "gb": 1, "mb": .001}, None),
    "speed": ({"rpm": 1, "k rpm": 1000}, "rpm"),
    "pixels": ({"mp": 1, "megapixels": 1, "megapixel": 1, "pixels": .000001}, "mp"),
    "duration": ({"s": 1, "sec": 1, "seconds": 1, "ms": .001, "min": 60}, "s"),
    "ordinal": ({"": 1}, ""),
}
NA = {"", "unknown", "none", "null", "n a", "not available", "unkwown"}
UNIT = re.compile(r"\b\d+(?:[.,]\d+)?[ -]*(?:tb|gb|mb|kb|rpm|mp|ghz|mhz|mm|cm|kg|pack(?:s)?|pcs)\b|\b\d+(?:[.,]\d+)?[ -]*k\b|\b\d+\s*[x×](?=\s|\d|$)", re.I)
PACK = re.compile(r"\b(\d+)[ -]*(?:pack|pcs)\b|\bpack of\s+(\d+)\b")
TITLE_CODE = re.compile(r"\b(?=[a-z0-9-]{4,24}\b)(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b")
ROLE = re.compile(r"\b(?:replacement|compatible with|fits|charger|battery pack|case|pouch|lens cap|remote|cable)\b")
FEATURES = ("title_cosine", "full_cosine", "title_exact", "rare_title_overlap", "creator_agreement",
            "description_overlap", "context_overlap", "creator_observed", "context_observed",
            "title_missing", "rare_title_code", "role_conflict", "pack_conflict",
            *(f"{slot}_{state}" for slot in (*IDS, *MEASURE) for state in ("agree", "conflict", "observed")))


def parse_number(text, slot):
    text = text.casefold().strip()
    if slot == "duration" and re.fullmatch(r"\d+(?::[0-5]\d){1,2}(?:\.\d+)?", text):
        return sum(float(term)*60**i for i, term in enumerate(reversed(text.split(":"))))
    if slot == "ordinal" and (track := re.fullmatch(r"(\d+)(?:/\d+)?", text)):
        return float(track.group(1))
    units, implicit = MEASURE[slot]
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z ]*)", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))
    if not match:
        return None
    number, unit = match.groups()
    scale = units.get(unit.strip() or implicit)
    return float(number)*scale if scale is not None else None


def clean_code(value, barcode=False):
    if UNIT.search(value):
        return ""
    return identifier(value, catalogue=barcode)


@dataclass(frozen=True)
class Record:
    text: tuple
    codes: tuple
    measurements: tuple
    title_codes: frozenset
    role: str
    pack: int | None


def project(props):
    physical = defaultdict(set)
    for key, raw in props.items():
        if raw is not None and normalize(str(raw)) not in NA:
            physical[key.casefold().strip()].add(str(raw).strip())
    values = {}
    collisions = []
    for slot, aliases in ALIASES.items():
        transform = normalize
        if slot in IDS:
            transform = lambda value: clean_code(value, slot == "barcode")
        elif slot in MEASURE:
            transform = lambda value: parse_number(value, slot)
        candidates = {transform(raw) for alias in aliases for raw in physical.get(alias, ())}
        candidates -= {None, ""}
        if len(candidates) > 1:
            collisions.append(slot)
        values[slot] = next(iter(candidates)) if len(candidates) == 1 else None
    raw_title = " ".join(sorted(raw for key in ALIASES["title"] for raw in physical.get(key, ())))
    title = values["title"] or ""
    raw_codes = TITLE_CODE.findall(UNIT.sub(" ", raw_title.casefold())) if title else []
    codes = frozenset(code for token in raw_codes if (code := clean_code(token)))
    pack = PACK.search(title)
    role = "accessory" if ROLE.search(title) else "bundle" if re.search(r"\b(?:bundle|kit)\b", title) else ""
    return Record(tuple((values[k] or "")[:limit] for k, limit in zip(TEXT, (320, 120, 480, 160))),
                  tuple(values[k] for k in IDS), tuple(values[k] for k in MEASURE),
                  codes, role, int(pack[1] or pack[2]) if pack else None), collisions


def project_graph(folder, ids):
    rows = {}
    conflicts = Counter()
    for uid, _, raw in vertices(folder):
        if uid in rows:
            raise ValueError("Duplicate source record")
        rows[uid], collisions = project(raw)
        conflicts.update(collisions)
    if rows.keys() != set(ids):
        raise ValueError("Source records do not match the frozen population")
    records = [rows[uid] for uid in ids]
    return records, {"schema_conflicts": dict(conflicts),
                     "typed_coverage": dict(zip((*TEXT, *IDS, *MEASURE), [sum(v is not None and v != "" for v in col)
                        for col in zip(*(r.text+r.codes+r.measurements for r in records))]))}


def tfidf(texts, config):
    if not any(texts):
        return csr_matrix((len(texts), 0), dtype=np.float32)
    try:
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 4),
                               min_df=2, max_df=config["max_ngram_df"],
                               dtype=np.float32).fit_transform(texts)
    except ValueError as exc:
        if any(message in str(exc) for message in ("empty vocabulary", "After pruning", "max_df corresponds")):
            return csr_matrix((len(texts), 0), dtype=np.float32)
        raise


class SharedEvidence:
    def __init__(self, records, data, config):
        self.records, self.data, self.config = records, data, config
        self.tokens = [tuple(frozenset(v.split()) for v in row.text) for row in records]
        self.frequency = Counter(t for row in self.tokens for t in row[0])
        self.code_frequency = Counter(t for row in records for t in row.title_codes)
        self.title = tfidf([r.text[0] for r in records], config)
        self.full = tfidf([" ".join(r.text) for r in records], config)

    def discover(self, with_fragments):
        """Fixed top-k per query; fragment profiles nominate witnesses only."""
        filtered = np.asarray(self.data["filtered"])
        found = {ordered(*p): 4 for p in self.data["discarded"]}

        def add(u, v, channel):
            pair = ordered(u, v)
            found[pair] = found.get(pair, 0) | channel

        def search(seeds, channel, owners=None):
            if not len(seeds) or not self.full.shape[1]:
                return
            transpose = self.full.T.tocsr()
            for i in range(0, len(seeds), 64):
                source = seeds[i:i+64]
                scores = (self.full[source] @ transpose).tocsr()
                for row, u in enumerate(source):
                    lo, hi = scores.indptr[row:row+2]
                    targets, score = scores.indices[lo:hi], scores.data[lo:hi]
                    keep = filtered[targets] != filtered[u]
                    targets, score = targets[keep], score[keep]
                    # At most one witness per target fragment in the fragment view.
                    seen = set()
                    for offset in np.lexsort((targets, -score)):
                        v = int(targets[offset])
                        group = owners[v] if owners is not None else v
                        if group not in seen:
                            add(u, v, channel)
                            seen.add(group)
                            if len(seen) == self.config["top_k"]:
                                break

        search(np.arange(len(filtered)), 1)
        blocks = defaultdict(list)
        for u, row in enumerate(self.records):
            for slot, code in enumerate(row.codes):
                if code:
                    blocks[slot, code].append(u)
            for code in row.title_codes:
                blocks[len(IDS), code].append(u)
        for block in blocks.values():
            if len(block) <= self.config["max_identifier_block"]:
                for u, v in combinations(block, 2):
                    if filtered[u] != filtered[v]:
                        add(u, v, 2)

        if with_fragments:
            index = self.data["index"]
            # Select one well-described record per fragment, deterministically.
            # The profile adds a search targeting distinct fragments, with no merge-triggered expansion.
            seeds = [max((index[u] for u in group), key=lambda u: (
                    bool(self.records[u].text[0]), sum(bool(c) for c in self.records[u].codes),
                    sum(bool(t) for t in self.records[u].text), len(self.records[u].text[0]), -u))
                    for group in self.data["groups"]]
            search(np.asarray(seeds), 8, self.data["atom"])
        return found

    def features(self, pairs):
        row_features = np.empty((len(pairs), len(FEATURES)), dtype=np.float32)
        u, v = pairs.T
        for j, mat in enumerate((self.title, self.full)):
            row_features[:, j] = np.asarray(mat[u].multiply(mat[v]).sum(axis=1)).ravel()
        for i, (a, b) in enumerate(pairs):
            x, y = self.records[a], self.records[b]
            s, t = self.tokens[a], self.tokens[b]
            rare = max((self.frequency[word]**-.5 for word in s[0]&t[0]), default=0.)
            code = any(self.code_frequency[c] <= self.config["max_identifier_block"]
                       for c in x.title_codes & y.title_codes)
            row_features[i, 2:13] = (bool(s[0]) and x.text[0] == y.text[0], rare,
                similarity(s[1], t[1]), similarity(s[2], t[2]), similarity(s[3], t[3]),
                bool(s[1] and t[1]), bool(s[3] and t[3]), not (s[0] and t[0]), code,
                bool(x.role and y.role and x.role != y.role),
                x.pack is not None and y.pack is not None and x.pack != y.pack)
            for j, (left, right) in enumerate(zip(x.codes+x.measurements, y.codes+y.measurements), 13):
                observed = left is not None and right is not None
                match = observed and left == right
                k = j-13
                if observed and k >= len(IDS):
                    slot = tuple(MEASURE)[k-len(IDS)]
                    tolerance = 2. if slot == "duration" else 0. if slot == "ordinal" else max(left, right)*.03
                    match = abs(left-right) <= tolerance
                start = 13+3*k
                row_features[i, start:start+3] = (match, observed and not match, observed)
        return row_features

    def train(self, seed):
        ledger = self.data["ledger"]
        pairs = np.asarray(sorted(ledger), dtype=np.int32).reshape(-1, 2)
        labels = np.asarray([ledger[tuple(p)] for p in pairs], dtype=np.int8)
        features = self.features(pairs)
        counts = np.bincount(labels, minlength=2)
        report = {"labels": len(labels), "positive": int(counts[1]), "ledger_cv_ap": None}
        if min(counts) < self.config["minimum_per_class"]:
            return None, None, features, pairs, labels, report
        model = LogisticRegression(C=self.config["verifier_c"], max_iter=500, random_state=seed)
        groups = np.asarray(components(len(self.records), ledger))[pairs[:, 0]]
        if len(set(groups)) >= 5:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The least populated class")
                folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(features, labels, groups))
            if all(len(test) and len(set(labels[train])) == 2 for train, test in folds):
                held_out = np.empty(len(labels))
                for train, test in folds:
                    held_out[test] = model.fit(features[train], labels[train]).predict_proba(features[test])[:, 1]
                report["ledger_cv_ap"] = float(average_precision_score(labels, held_out))
        model.fit(features, labels)
        support = Support(features, labels, self.config)
        report["positive_support_radius"] = support.radius
        return model, support, features, pairs, labels, report


class Support:
    """Positive-ledger proximity is an abstention heuristic, not deployment calibration."""
    def __init__(self, features, labels, config):
        self.k = config["neighbors"]
        self.scale = np.maximum(features.std(axis=0), config["scale_floor"])
        positives = features[labels == 1]/self.scale
        if len(positives) <= self.k:
            raise ValueError("Too few positive ledger examples to estimate support")
        self.tree = KDTree(positives)
        dist = self.tree.query(positives, k=self.k+1)[0][:, -1]
        self.radius = float(np.quantile(dist, config["support_quantile"]))+1e-6

    def accepts(self, x):
        return self.tree.query(x/self.scale, k=self.k)[0][:, -1] <= self.radius


def evidence_gate(features, scope, config):
    """Scope 0 is a discarded edge, 1 is otherwise within raw, 2 is disconnected."""
    ids = features[:, 13:22:3].astype(bool)
    conflicts = features[:, 14:22:3].astype(bool)
    numeric = features[:, 22::3].astype(bool)
    disagreements = features[:, 23::3].astype(bool)
    title = features[:, 0] >= config["title_similarity"]
    creator = features[:, 4] >= config["context_similarity"]
    context = np.max(features[:, 5:7], axis=1) >= config["context_similarity"]
    technical = np.any(numeric[:, :-1], axis=1)  # An ordinal alone is weak corroboration.
    explicit = np.any(ids, axis=1)
    distinctive = features[:, 3] >= config["rare_token_weight"]
    title_code = features[:, 10].astype(bool)
    contradiction = (conflicts[:, 2] | features[:, 11].astype(bool) | features[:, 12].astype(bool)
                     | (conflicts[:, 1] & ~ids[:, 2])
                     | (disagreements[:, 0] & ~ids[:, 2]))
    strong = ((explicit & (title | creator)) | (title & distinctive & technical & (creator | context))
              | (title & title_code & creator & technical))
    supported = strong | ((scope != 2) & title & (creator | context) & (distinctive | technical | title_code))
    return supported & ~contradiction

