"""Matched seed-31 verifier experiment, using frozen V2 recovery."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter

from verifier import Evidence, TypedEvidence, LedgerSupport, anchored, extract, run, np
from diagnose import exposure_curve, overlap_curve
from evaluate import audit_arm, gold_for, measure
from inputs import file_hash, jobs, owners, read_json
from recovery import Link, recover
from sklearn.metrics import average_precision_score

HERE=Path(__file__).resolve().parent
OUT=HERE/"development"
PROTOCOL=read_json(HERE/"protocol.json")


def provenance():
    return {p.name:file_hash(p) for p in (HERE/"protocol.json", HERE/"verifier.py",Path(__file__))}


def pack(p,n):
    return p[:,0].astype(np.int64)*n+p[:,1]


def evidence(engine, pairs, discarded, selective, seed):
    start=perf_counter()
    model,tp,tf,y,summary=engine.train()
    support=LedgerSupport(tf,PROTOCOL) if selective else None
    used=np.empty(len(pairs),dtype=np.float64)
    raw=np.empty_like(used)
    abstain=np.zeros(len(pairs),dtype=bool)
    for lo in range(0,len(pairs),4096):
        hi=min(lo+4096,len(pairs))
        f=engine.features(pairs[lo:hi])
        score=model.predict_proba(f)[:,1]
        if selective:
            ok=anchored(f,discarded[lo:hi])
            if np.any(ok):
                ok[ok]=support.mask(f[ok])
            abstain[lo:hi]=~ok
        raw[lo:hi]=score
        used[lo:hi]=np.where(abstain[lo:hi],0,score)
    return (used,raw,abstain,dict(**summary,fit_and_score_seconds=perf_counter()-start,
            support_radius=support.radius if support else None,fit_seed=seed),
            dict(train_pairs=tp,train_features=tf,train_labels=y,coef=model.coef_,
                 intercept=model.intercept_,classes=model.classes_))


def independently_score(assignment, gold_idx):
    codes=assignment.astype(np.int64)*(len(gold_idx)+1)+gold_idx
    _, intersections=np.unique(codes,return_counts=True)
    predicted=np.bincount(assignment)
    actual=np.bincount(gold_idx)
    def choose(s):
        return int((s*(s-1)//2).sum())
    tp=choose(intersections)
    p,t=choose(predicted),choose(actual)
    return dict(tp=tp,fp=p-tp,fn=t-tp,precision=tp/p if p else 0.,
                recall=tp/t if t else 0.,f1=2*tp/(p+t) if p+t else 0.)


def ratio(a,b):
    return float(a/b) if b else None


def audit(job,data,cache,pairs,results,kind,source_scopes,truth,folder,expected,t0):
    n=len(data["ids"])
    labels=[truth[u] for u in data["ids"]]
    _, gold_idx=np.unique(labels,return_inverse=True)
    match=gold_idx[pairs[:,0]]==gold_idx[pairs[:,1]]
    ca=cache["candidates"]
    retrieved=(gold_idx[ca[:,0]]==gold_idx[ca[:,1]])
    raw=np.asarray(data["raw"])
    bit=ca[:,2]
    anchor_scopes=np.where(bit&4!=0,0,np.where(raw[ca[:,0]]==raw[ca[:,1]],1,2))
    path=run.OUT/job["id"]/"feasibility.json"
    diag=read_json(path)
    require_v1=independently_score(np.asarray(data["atom"]),gold_idx)
    if require_v1!=diag["baseline"]["v1"]:
        raise ValueError("Independent V1 metric mismatch")
    actual_p=2*require_v1["tp"]+require_v1["fp"]+require_v1["fn"]
    base_p=require_v1["tp"]+require_v1["fp"]
    edges=cache["fragment_pairs"]
    sizes=[len(g) for g in data["groups"]]
    windows=cache["fragment_windows"]
    m=cache["counts"]
    prefix=np.r_[0,np.cumsum(match)]
    true_counts=prefix[windows[:,1]]-prefix[windows[:,0]]
    vetoes={tuple(map(int,p)) for p in cache["vetoes"]}
    not_veto=np.asarray([tuple(map(int,p)) not in vetoes for p in edges])
    output={}
    assignments={}
    for arm in kind:
        used,prior,abstained,model,_=results[arm]
        start=perf_counter()
        if arm!="A" and used is results["A"][0]:
            output[arm]={**output["A"],"verifier":model,"reused_recovery":"A exact evidence"}
            assignments[arm]=assignments["A"]
            continue
        mass=cache["masses"] if used is results["A"][0] else np.add.reduceat(used,windows[:,0])
        q=mass/m
        eligible=np.flatnonzero(not_veto&(q>run.CONFIG_DATA["tau"])&(m<=run.CONFIG_DATA["max_group_added_pairs"]))
        util=(2*mass-m)/(2*base_p+m)
        rank=eligible[np.lexsort((edges[eligible,1],edges[eligible,0],-util[eligible]))]
        disjoint=overlap_curve(rank,edges)
        bank={tuple(map(int,e)):Link(float(s),int(k),float(p)) for e,s,k,p in zip(edges,mass,m,q)}
        replay=HERE.parents[0]/"reports/v2_diagnostic_replays"/f"{job['id']}.json"
        replay_hash=None
        if arm=="A" and data["family"]=="musicbrainz":
            recorded=read_json(replay)
            final, trace, rejected=recorded["partition"], recorded["history"], recorded["rejections"]
            replay_hash=file_hash(replay)
        else:
            parts, trace, rejected=recover(sizes,bank,vetoes,"f1",run.CONFIG_DATA,lambda _:None)
            final=[sorted(u for i in group for u in data["groups"][i]) for group in parts]
        details=audit_arm(data,final,trace,truth,diag,bank)
        assignment=np.asarray(owners(final,data["index"]),dtype=np.int32)
        score=independently_score(assignment,gold_idx)
        if any(score[k]!=details[k] for k in score):
            raise ValueError("Independent recovery metric mismatch")
        if replay_hash and recorded["v2"]!=details:
            raise ValueError("Saved MusicBrainz replay mismatch")
        assignments[arm]=assignment
        kept=~abstained
        before_positive=prior>.5
        scopes={}
        for i,name in enumerate(("discarded_original_edge","other_same_raw_component","disconnected_raw_components")):
            p=source_scopes==i
            a=anchor_scopes==i
            scopes[name]=dict(implied=int(p.sum()),implied_true=int(match[p].sum()),
                 mean_score=float(used[p].mean()) if np.any(p) else None,
                 anchor_count=int(a.sum()), anchor_true=int(retrieved[a].sum()),
                 anchor_precision=ratio(retrieved[a].sum(),a.sum()),
                 support_rate=ratio((kept&p).sum(),p.sum()),abstained_true=int((abstained&p&match).sum()),
                 suppressed_false_positive_scores=int((abstained&p&~match&before_positive).sum()))
        slopes=exposure_curve(rank,true_counts,m,diag["outside"])
        disjoint_curve=exposure_curve(disjoint,true_counts,m,diag["outside"])
        full_tp=int(true_counts[eligible].sum())
        full_exposure=int(m[eligible].sum())
        top=rank[:25]
        false_candidates=int((abstained&~match&before_positive).sum())
        # Compare the same typed model with and without support gating at the
        # initial proposal boundary, without running another recovery arm.
        proposed_prior=np.add.reduceat(prior,windows[:,0])/m
        prior_eligible=not_veto&(proposed_prior>run.CONFIG_DATA["tau"])&(m<=run.CONFIG_DATA["max_group_added_pairs"])
        gated=np.zeros(len(m),dtype=bool)
        gated[eligible]=True
        removed=prior_eligible&~gated
        output[arm]=dict(metrics=details,verifier=model, replay_source_sha256=replay_hash,
             recovered_cluster_precision=score["precision"], recovery_seconds=perf_counter()-start,
             rejection_counts=rejected, harmful_large_merges=sum(x["pairs"]>=PROTOCOL["pathological_merge_min_pairs"]
                   and x["true_pairs"]/x["pairs"]<PROTOCOL["pathological_merge_max_precision"] for x in trace),
             retrieved_precision=float(retrieved.mean()), retrieval_recovery=diag["retrieval_recall"],
             eligible_exposure=full_exposure,eligible_true=full_tp,eligible_precision=ratio(full_tp,full_exposure),
             top25_precision=ratio(true_counts[top].sum(),m[top].sum()),
             disjoint_precision=ratio(true_counts[disjoint].sum(),m[disjoint].sum()),
             curve=slopes,disjoint_curve=disjoint_curve,scopes=scopes,
             support_coverage=float(kept.mean()),abstention_rate=float(abstained.mean()),
             true_abstained=int((abstained&match).sum()),true_positive_scores_suppressed=int((abstained&match&before_positive).sum()),
             false_positive_scores_suppressed=false_candidates,
             initial_proposals_removed_by_abstention=int(removed.sum()),
             initial_implied_true_removed=int(true_counts[removed].sum()),
             initial_implied_false_removed=int((m[removed]-true_counts[removed]).sum()),
             score_quantiles=np.quantile(used,[0,.1,.5,.9,.99,1]).tolist(),
             pair_ap=float(average_precision_score(match,used)) if np.any(match) else None)
        run.save(folder/f"{arm}.merge_trace.json",trace)
    run.write_arrays(folder/"partitions.npz",ids=np.asarray(data["ids"]),**assignments)
    run.save(folder/"result.json",dict(id=job["id"],dataset=job["dataset"],threshold=job["threshold"],
             seed=31,identity=expected, baseline=diag["baseline"], arms=output,
             peak_ram_bytes=run.process_peak(),seconds=perf_counter()-t0,
             oracle_queries=0,ledger_size=len(data["ledger"]),
             membership_sha256=file_hash(folder/"partitions.npz")))


def worker(job):
    start=perf_counter()
    folder=OUT/job["id"]
    frozen=run.OUT/job["id"]/"evidence.npz"
    meta=read_json(frozen.with_name("cache.json"))
    expected=dict(source=provenance(), frozen=run.identity(job), evidence=meta["evidence_sha256"])
    receipt=folder/"result.json"
    if receipt.is_file():
        previous=read_json(receipt)
        if previous["identity"]!=expected or file_hash(folder/"partitions.npz")!=previous["membership_sha256"]:
            raise ValueError("Mismatching completed comparison")
        return
    data=run.load_input(job)
    if file_hash(frozen)!=meta["evidence_sha256"] or meta["identity"]!=run.identity(job):
        raise ValueError("Original immutable evidence checksum")
    with np.load(frozen,allow_pickle=False) as f:
        cache={key:f[key] for key in ("record_ids","fragment_owner","train_pairs","train_labels","pairs",
                                      "scores","fragment_pairs","fragment_windows","masses","counts","vetoes","candidates")}
    if cache["record_ids"].tolist()!=data["ids"] or cache["fragment_owner"].tolist()!=data["atom"]:
        raise ValueError("Frozen window identity")
    n=len(data["ids"])
    pairs=cache["pairs"]
    discarded=np.asarray(data["discarded"],dtype=np.int64).reshape(-1,2)
    is_discarded=np.isin(pack(pairs,n),pack(discarded,n))
    raw=np.asarray(data["raw"])
    scopes=np.where(is_discarded,0,np.where(raw[pairs[:,0]]==raw[pairs[:,1]],1,2))
    old=cache["scores"]
    old_data=data["attributes"]
    repaired,structure,check=extract(job,data)
    changes=sum(x!=y for x,y in zip(old_data,repaired))
    check["changed_record_projections"]=changes
    run.save(folder/"attribute_audit.json",check)
    a=(old,old,np.zeros(len(pairs),dtype=bool),dict(**meta["verifier"],reused=True,fit_and_score_seconds=0.),{})
    args={**data,"attributes":repaired}
    b=evidence(Evidence(args,run.CONFIG_DATA),pairs,is_discarded,False,31) if changes else a
    if data["family"]=="musicbrainz":
        c=b
    else:
        c=evidence(TypedEvidence(args,run.CONFIG_DATA,structure),pairs,is_discarded,True,31)
    for arm, entry in (("B",b),("C",c)):
        if entry is not a and (arm=="B" or entry is not b):
            used,prior,abstained,summary,fit=entry
            run.write_arrays(folder/f"{arm}.evidence.npz",score=used,raw_evidence=prior,abstained=abstained,**fit)
    # The only unrestricted gold read is in this post-hoc evaluation block.
    audit(job,data,cache,pairs,dict(A=a,B=b,C=c),PROTOCOL["arms"],scopes,gold_for(job),folder,expected,start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    args=parser.parse_args()
    worker(next(j for j in jobs() if j["id"]==args.job))


if __name__=="__main__":
    main()


