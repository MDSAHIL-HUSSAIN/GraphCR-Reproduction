"""Post-hoc raw attribute audit. Does not train or change the frozen verifier."""
import csv
from collections import Counter
import re

import run
import numpy as np

from inputs import ROOT, file_hash, jobs, read_json, vertices
from evidence import identifier
from evaluate import gold_for

OUT = ROOT/"research/reports/GRAPHCR_V2_RAW_ATTRIBUTE_AUDIT.json"
ACCESSORY = re.compile(r"\b(?:case|bag|charger|battery|tripod|adapter|strap|protector|filter|hood|remote)\b",re.I)
BUNDLE = re.compile(r"\b(?:bundle|kit|body only|body-only)\b",re.I)


def describe(pairs, truth, fields):
    u,v = pairs.T
    match = truth[u]==truth[v]
    def item(mask):
        n = int(mask.sum())
        tp = int((mask&match).sum())
        return dict(pairs=n,true=tp,precision=tp/n if n else None)
    result={"all":item(np.ones(len(u),dtype=bool))}
    for name, a in fields.items():
        both=(a[u]!="")&(a[v]!="")
        result[name+"_agreement"]=item(both&(a[u]==a[v]))
        result[name+"_disagreement"]=item(both&(a[u]!=a[v]))
        result[name+"_missing"]=item(~both)
    return result


def main():
    base=ROOT/'data/raw/ALMSER/benchmark_tasks/lspc_computers/sources'
    raw={}
    for file in base.glob('*.csv'):
        with file.open(encoding='latin1',newline='') as stream:
            raw.update((f"{file.stem}_{r['id']}",r) for r in csv.DictReader(stream,delimiter=';'))
    summaries={}
    for job in jobs():
        if job["dataset"] not in ("dexter_c0","wdc","musicbrainz") or job["threshold"] not in (.3,.35,-1):
            continue
        cache=run.OUT/job["id"]/"evidence.npz"
        meta=read_json(cache.with_name("cache.json"))
        if file_hash(cache)!=meta["evidence_sha256"]:
            raise ValueError("Evidence identity")
        records={uid:p for uid,_,p in vertices(ROOT/job["input_graph"])}
        gold=gold_for(job)
        with np.load(cache,allow_pickle=False) as f:
            ids=f["record_ids"].tolist()
            datasets={"ledger":f["train_pairs"],"retrieved":f["candidates"][:,:2],"verified_implied":f["pairs"]}
        yy=np.asarray([gold[u] for u in ids])
        ps=[records[uid] for uid in ids]
        family=job["dataset"]
        row={"records":len(ids)}
        if family=="wdc":
            keys=("title","description","brand","Part Number","Capacity","Spindle Speed")
            row["raw_counts"]={k:sum(bool(p[k].strip()) for p in ps) for k in keys}
            row["raw_mismatches"]={k:sum(p[k]!=raw[uid][k] for uid,p in zip(ids,ps)) for k in keys}
            fields={"typed_part":np.asarray([identifier(p["Part Number"]) for p in ps])}
            for key in ("Capacity","Spindle Speed"):
                # Literal normalized equality, no learned conversion or acceptance.
                fields[key]=np.asarray([" ".join(p[key].casefold().split()) for p in ps])
            row["usable_parts"]=sum(bool(x) for x in fields["typed_part"])
        elif family=="dexter_c0":
            names=("model","model id","model number","manufacturer part number")
            fields={"raw_model":np.asarray([next((identifier(p[k]) for k in names if k in p and identifier(p[k])),"")
                                           for p in ps])}
            row["raw_counts"]={k:sum(bool(p.get(k,"").strip()) for p in ps)
                               for k in (*names,"<page title>","brand","brand name","manufacturer")}
            row["title_accessory_tokens"]=sum(bool(ACCESSORY.search(p.get("<page title>",""))) for p in ps)
            row["title_bundle_tokens"]=sum(bool(BUNDLE.search(p.get("<page title>",""))) for p in ps)
        else:
            fields={k:np.asarray([" ".join(p.get(k,"").casefold().split()) for p in ps])
                    for k in ("title","artist","album","length","number")}
            row["raw_counts"]={k:sum(bool(s) for s in a) for k,a in fields.items()}
        row["field_strata"]={key:describe(p,yy,fields) for key,p in datasets.items()}
        summaries[job["id"]]=row
    run.save(OUT,summaries)


if __name__=="__main__":
    main()

