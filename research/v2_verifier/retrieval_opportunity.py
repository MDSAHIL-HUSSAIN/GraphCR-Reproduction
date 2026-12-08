"""Post-comparison Dexter retrieval audit using fixed typed identifier blocks."""
from collections import defaultdict
from itertools import combinations
from time import perf_counter

from verifier import extract, run, np
from evaluate import gold_for
from inputs import ROOT, jobs, file_hash, read_json

OUT=ROOT/"research/reports/GRAPHCR_V2_DEXTER_RETRIEVAL_OPPORTUNITY.json"


def main():
    summary=read_json(ROOT/"research/reports/GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.json")
    if len(summary["rows"])!=13:
        raise ValueError("Controlled comparison must be complete")
    output=[]
    for job in jobs():
        if not job["dataset"].startswith("dexter"):
            continue
        start=perf_counter()
        data=run.load_input(job)
        repaired, typed, metadata=extract(job,data)
        blocks=defaultdict(list)
        for i,fields in enumerate(typed):
            for slot in range(4):
                for code in fields[slot]:
                    blocks[slot,code].append(i)
        candidates={}
        filtered=data["filtered"]
        filtered_scopes=0
        skipped=0
        for (slot,_),records in blocks.items():
            if len(records)>run.CONFIG_DATA["max_identifier_block"]:
                skipped+=1
                continue
            for u,v in combinations(records,2):
                if filtered[u]!=filtered[v]:
                    candidates[u,v]=candidates.get((u,v),0)|(1<<slot)
        cache=run.OUT/job["id"]/"evidence.npz"
        if file_hash(cache)!=read_json(cache.with_name("cache.json"))["evidence_sha256"]:
            raise ValueError("Frozen candidate cache changed")
        with np.load(cache,allow_pickle=False) as f:
            old={tuple(map(int,p[:2])) for p in f["candidates"]}
        added=candidates.keys()-old
        # The typed block retrieval above is complete before this post-hoc read.
        gold=gold_for(job)
        truth=[gold[u] for u in data["ids"]]
        raw=data["raw"]
        tp=lambda pairs:sum(truth[u]==truth[v] for u,v in pairs)
        old_tp=tp(old)
        added_tp=tp(added)
        outside=read_json(cache.with_name("feasibility.json"))["outside"]
        output.append(dict(id=job["id"], miss_scope=outside, frozen_candidates=len(old),
                           frozen_true=old_tp, typed_candidates=len(candidates), extra_candidates=len(added),
                           extra_true=added_tp, extra_precision=added_tp/len(added) if added else None,
                           extra_disconnected_true=sum(truth[u]==truth[v] and raw[u]!=raw[v] for u,v in added),
                           coverage_before=old_tp/outside, coverage_with_union=(old_tp+added_tp)/outside,
                           skipped_identifier_blocks=skipped, seconds=perf_counter()-start))
    run.save(OUT,dict(rows=output,block_cap=run.CONFIG_DATA["max_identifier_block"],
                      method="Exact same-slot model, part, barcode or title-model blocks. Retrieval diagnostic only.",
                      oracle_calls=0))


if __name__=="__main__":
    main()

