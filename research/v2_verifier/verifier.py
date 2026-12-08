"""Versioned schema correction and selective catalogue verifier."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"v2"))

import run
import numpy as np
from sklearn.neighbors import KDTree

from evidence import Evidence, FEATURES, identifier, normalize
from inputs import FIELDS, ROOT, file_hash, vertices

EXTRA = ("typed_model", "typed_part", "typed_barcode", "typed_title_key",
         "has_model_conflict", "has_part_conflict", "has_barcode_conflict",
         "brand_match", "category_overlap", "role_match", "role_disagree",
         "capacity_agree", "capacity_disagree", "capacity_observed",
         "rpm_agree", "rpm_disagree", "rpm_observed", "mp_agree", "mp_disagree", "mp_observed")

MODEL = ("model", "model id", "model number")
PART = ("part number", "manufacturer part number", "mpn")
BARCODE = ("ean", "upc", "gtin")
CAPACITY = ("capacity", "storage capacity", "hard drive capacity")
RPM = ("spindle speed",)
MP = ("effective pixels", "effective megapixels", "megapixel", "megapixels")
CATEGORY = ("category", "sub-category", "camera type", "product type")
BRAND = ("brand", "brand name", "manufacturer")
ROLE = re.compile(r"\b(?:bundle|kit|body only|replacement|compatible with|fits|charger|battery|case|pouch|lens cap|remote|cable)\b")
TYPICAL_MODEL = re.compile(r"\b(?=[a-z0-9-]{4,24}\b)(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*[0-9])[a-z0-9]+(?:-[a-z0-9]+)*\b")
UNITS = {"tb":1000., "gb":1., "mb":.001, "rpm":1., "mp":1., "megapixel":1., "megapixels":1.}
BAD_VALUE = {"", "unknown", "unkwown", "none", "null", "n a", "not available"}
META = ("id", "recid", "gtid", "spec_id", "graphlabel", "cluster_id", "label", "srcid")


def key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def value(raw):
    return "" if raw is None or normalize(str(raw)) in BAD_VALUE else str(raw).strip()


def schema(props, allowed):
    """A physical alias collision is flagged and the entire canonical field withheld."""
    grouped = defaultdict(set)
    for name, raw in props.items():
        k = key(name)
        v = str(raw) if k in allowed and raw is not None and str(raw).strip() else ""
        if v:
            grouped[k].add(v)
    conflicts = sorted(k for k,s in grouped.items() if len(s)>1)
    return {k:next(iter(s)) for k,s in grouped.items() if len(s)==1}, conflicts


def first(props, names):
    return next((props[n] for n in names if n in props), "")


def numbers(props, names, units, implicit=None):
    found = set()
    for name in names:
        field = props.get(name,"").casefold().replace(",", "")
        for amount, unit in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*([a-z]+)?",field):
            unit = unit or implicit
            if unit in units:
                found.add(round(float(amount)*UNITS[unit],6))
    return next(iter(found)) if len(found)==1 else 0.


def model_set(props, names, barcode=False):
    return frozenset(code for k in names
                     for code in (identifier(props.get(k,""),catalogue=barcode),) if code)


def typed(props, title):
    props = {k:value(v) for k,v in props.items() if value(v)}
    raw_title = title.casefold()
    title_keys = frozenset(code for token in TYPICAL_MODEL.findall(raw_title)
                           if not re.fullmatch(r"\d+(?:gb|tb|mb|mp|rpm|mm|mhz|ghz|pack|x)",token)
                           for code in (identifier(token),) if code)
    roles = set(ROLE.findall(normalize(title)))
    role = ("accessory" if roles & {"replacement","compatible with","fits","charger","battery","case","pouch","lens cap","remote","cable"}
            else "bundle" if roles & {"bundle","kit"} else "body" if "body only" in roles else "")
    return (model_set(props,MODEL),model_set(props,PART),model_set(props,BARCODE,True),title_keys,
            frozenset(normalize(first(props,BRAND)).split()),
            frozenset(normalize(first(props,CATEGORY)).split()),role,
            numbers(props,CAPACITY,{"gb","mb","tb"}),
            numbers(props,RPM,{"rpm"},"rpm"),
            numbers(props,MP,{"mp","megapixel","megapixels"},"mp"))


def extract(job, data):
    family=data["family"]
    aliases=FIELDS[family]
    allowed={key(a) for names in aliases.values() for a in names}
    if family!="musicbrainz":
        allowed.update((*MODEL,*PART,*BARCODE,*CAPACITY,*RPM,*MP,*CATEGORY,*BRAND))
    if set(META)&allowed or any(k.startswith("famer_") for k in allowed):
        raise ValueError("Matching projection includes forbidden metadata")
    graph=ROOT/job["input_graph"]
    original=graph/"vertices.json"
    vendor=ROOT/"vendor/graphCR/test_data/DS2-MusicBrainz"/graph.name/"vertices.json"
    if family=="musicbrainz" and file_hash(original)!=file_hash(vendor):
        raise ValueError("MusicBrainz raw metadata provenance differs")
    by_id, sources, collisions, present = {},Counter(),Counter(),Counter()
    for uid,_,props in vertices(graph):
        if uid in by_id:
            raise ValueError("Duplicate raw record ID")
        clean,bad=schema(props,allowed)
        by_id[uid]=clean
        collisions.update(bad)
        sources.update(clean.keys())
    if set(by_id)!=set(data["ids"]):
        raise ValueError("Raw metadata and cached record IDs differ")
    other=[]
    structured=[]
    for uid in data["ids"]:
        row=by_id[uid]
        # B reimplements the old projection with canonicalized names only. Preserve
        # placeholder strings in the old numeric and ID representations if present.
        projected={k:first(row,tuple(map(key,names))) for k,names in aliases.items()}
        other.append(projected)
        if family!="musicbrainz":
            typed_row=typed(row,projected["title"])
            structured.append(typed_row)
            present.update(k for k,v in enumerate(typed_row) if v)
    return other,structured,dict(raw_fields_present=dict(sources),
                                     canonical_alias_collisions=dict(collisions),
                                     typed_field_counts=dict(present),
                                     vendor_musicbrainz_vertices_sha256=file_hash(vendor) if family=="musicbrainz" else None,
                                     permitted_raw_fields=sorted(allowed))


class TypedEvidence(Evidence):
    def __init__(self,data,config,structured):
        super().__init__(data,config)
        self.structured=structured
        self.postings=Counter(code for row in structured for code in row[3])
        self.numeric=np.asarray([row[7:] for row in structured],dtype=np.float32)

    def features(self,pairs):
        base=super().features(pairs)
        extra=np.empty((len(pairs),len(EXTRA)),dtype=np.float32)
        for i,(a,b) in enumerate(pairs):
            x,y=self.structured[a], self.structured[b]
            match=[bool(x[j]&y[j]) for j in range(3)]
            conflict=[bool(x[j] and y[j] and not match[j]) for j in range(3)]
            extra[i,:11]=(*match, any(self.postings[c]<=128 for c in x[3]&y[3]), *conflict, bool(x[4]&y[4]),
                          bool(x[5]&y[5]), bool(x[6] and x[6]==y[6]), bool(x[6] and y[6] and x[6]!=y[6]))
        l,r=self.numeric[pairs[:,0]],self.numeric[pairs[:,1]]
        obs=(l>0)&(r>0)
        diff=np.abs(l-r)>np.maximum(.001,.03*np.maximum(l,r))
        extra[:,11::3]=obs&~diff
        extra[:,12::3]=obs&diff
        extra[:,13::3]=obs
        return np.column_stack((base,extra))


def anchored(X, discarded):
    t=X[:,len(FEATURES):].astype(bool)
    brand=t[:,7]
    common_text=X[:,0]>=.5
    documented=(t[:,0]|t[:,1])&(brand|common_text)
    rare_title=t[:,3]&brand&common_text
    corroboration=(X[:,2]>0)&brand&t[:,8]&t[:,11]&t[:,14]
    return discarded|t[:,2]|documented|rare_title|corroboration


class LedgerSupport:
    def __init__(self, features, protocol):
        self.k=protocol["support_neighbors"]
        self.scale=np.maximum(features.std(axis=0),protocol["support_scale_floor"])
        train=features/self.scale
        self.tree=KDTree(train)
        dist=self.tree.query(train,k=self.k+1,return_distance=True)[0][:,-1]
        self.radius=float(np.quantile(dist,protocol["support_quantile"]))+1e-6

    def mask(self, features):
        distances=self.tree.query(features/self.scale,k=self.k,return_distance=True)[0][:,-1]
        return distances<=self.radius


