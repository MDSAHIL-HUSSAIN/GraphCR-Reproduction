"""Post-hoc attribution of WDC accepted pair exposure to candidate scope."""
from collections import Counter, defaultdict
from itertools import product
import re

from verifier import extract, run
from evaluate import gold_for
from inputs import ROOT, jobs, ordered, read_json

OUTPUT=ROOT/"research/reports/GRAPHCR_V2_WDC_ACCEPTED_SCOPE.json"


def main():
    job=next(j for j in jobs() if j["dataset"]=="wdc")
    data=run.load_input(job)
    gold=gold_for(job)
    _,typed,_=extract(job,data)
    raw=data["raw"]
    discarded=set(data["discarded"])
    out={}
    for arm in ("A","B","C"):
        trace=read_json(ROOT/f"research/v2_verifier/development/{job['id']}/{arm}.merge_trace.json")
        groups={k:list(g) for k,g in enumerate(data["groups"])}
        counts=defaultdict(Counter)
        witnesses=[]
        malformed_title_keys=Counter()
        for op in trace:
            left,right=groups.pop(op["left"]),groups.pop(op["right"])
            groups[op["new"]]=left+right
            for one,two in product(left,right):
                u,v=ordered(data["index"][one],data["index"][two])
                is_true=gold[one]==gold[two]
                layer=("disconnected" if raw[u]!=raw[v] else
                       "discarded_direct" if (u,v) in discarded else "same_raw_other")
                counts[layer]["tp" if is_true else "fp"]+=1
                shared=typed[u][3]&typed[v][3]
                if arm=="C" and layer=="disconnected" and shared and all(re.fullmatch(r"[0-9]+(?:gb|tb|mb|mp|rpm|mm|mhz|ghz|pack|x)",k) for k in shared):
                    malformed_title_keys["tp" if is_true else "fp"]+=1
                if arm=="C" and layer=="disconnected" and not is_true and len(witnesses)<10:
                    witnesses.append(dict(one=data["attributes"][u]["title"],
                                          two=data["attributes"][v]["title"],
                                          shared_typed_model=sorted(typed[u][0]&typed[v][0]),
                                          shared_typed_part=sorted(typed[u][1]&typed[v][1]),
                                          shared_title_keys=sorted(typed[u][3]&typed[v][3])))
        if sum(r["tp"] for r in counts.values())!=sum(t["true_pairs"] for t in trace) or sum(
            r["fp"] for r in counts.values())!=sum(t["false_pairs"] for t in trace):
            raise ValueError("Trace totals do not reconcile")
        out[arm]=dict(scopes=dict(counts),witnesses=witnesses,unit_or_pack_only_title_keys=dict(malformed_title_keys))
    run.save(OUTPUT,out)


if __name__=="__main__":
    main()



