"""Serialize source attributes and obtain one symmetric score per retained edge."""
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


SCHEMAS = {
    "dexter": (
        ("title", ("<page title>", "name")),
        ("brand", ("brand", "brand name", "manufacturer")),
        ("model", ("model", "model id", "model number", "manufacturer part number")),
        ("barcode", ("ean", "upc", "gtin")),
        ("megapixels", ("effective pixels", "megapixel", "megapixels")),
        ("description", ("short description", "product description")),
    ),
    "musicbrainz": (
        ("title", ("title",)), ("artist", ("artist",)), ("album", ("album",)),
        ("track", ("number",)), ("duration", ("length",)),
    ),
    "wdc": (
        ("title", ("title",)), ("brand", ("brand", "manufacturer")),
        ("part number", ("part number",)), ("capacity", ("capacity",)),
        ("spindle speed", ("spindle speed",)), ("description", ("description",)),
    ),
}


def serialize(properties, family):
    schema = SCHEMAS[family]
    allowed = {alias for _, aliases in schema for alias in aliases}
    values = {}
    for key, raw in properties.items():
        key = unicodedata.normalize("NFKC", key).strip().casefold()
        if key in allowed and raw is not None:
            value = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(raw))).strip().casefold()
            if value:
                values.setdefault(key, set()).add(value)
    parts = []
    for name, aliases in schema:
        field = sorted({v for alias in aliases for v in values.get(alias, ())})
        if field:
            parts.append(f"{name}: " + " / ".join(field)[:(160 if name == "description" else 120)])
    return " | ".join(parts)


def documents(entities, family):
    record_text = {record: serialize(entity.properties, family) for record, entity in entities.items()}
    texts = sorted(set(record_text.values()))
    lookup = {t: i for i, t in enumerate(texts)}
    return texts, {record: lookup[t] for record, t in record_text.items()}


def lexical_vectors(texts):
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32,
                           norm="l2").fit_transform(texts)


def edge_cosine(matrix, positions):
    scores = np.empty(len(positions), dtype=np.float32)
    for start in range(0, len(positions), 2048):
        u, v = positions[start:start+2048].T
        left, right = matrix[u], matrix[v]
        products = left.multiply(right) if hasattr(left, "multiply") else left*right
        scores[start:start+len(u)] = np.asarray(products.sum(axis=1)).ravel()
    if not np.isfinite(scores).all() or np.any(abs(scores) > 1.001):
        raise ValueError("Invalid edge cosine")
    return scores.clip(-1., 1.)
