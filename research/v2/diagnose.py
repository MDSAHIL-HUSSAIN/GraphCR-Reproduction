"""Read-only evidence audit and a narrowly scoped frozen MusicBrainz replay."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
import random

import run
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from evidence import Evidence, FEATURES
from evaluate import audit_arm, gold_for, measure
from inputs import ROOT, edge_rows, file_hash, jobs, read_json, vertices
from recovery import Link, recover

DEST = ROOT/"research/reports/GRAPHCR_V2_FEASIBILITY_DIAGNOSIS.json"


def require(yes, message):
    if not yes:
        raise ValueError(message)


def ratio(a,b):
    return float(a/b) if b else None


def n_sample(n, size=8192):
    return np.sort(np.random.default_rng(731).choice(n, min(n,size), replace=False))


def aggr(ys, score, features, support):
    n = len(ys)
    if not n:
        return {"n": 0}
    k = int(ys.sum())
    return dict(n=n, true=k, prevalence=k/n, mean_score=float(score.mean()),
                score_quantiles=np.quantile(score,[0,.1,.5,.9,.99,1]).tolist(),
                brier=float(np.mean((ys-score)**2)),
                ap=float(average_precision_score(ys,score)) if k else None,
                auc=float(roc_auc_score(ys,score)) if 0<k<n else None,
                support_distance_median=float(np.median(support)) if len(support) else None,
                outside_ledger_support=float((support>1).mean()) if len(support) else None,
                feature_means=dict(zip(FEATURES, features.mean(axis=0).astype(float).tolist())),
                positive_feature_means=dict(zip(FEATURES, features[ys].mean(axis=0).astype(float).tolist())) if k else {},
                negative_feature_means=dict(zip(FEATURES, features[~ys].mean(axis=0).astype(float).tolist())) if k<n else {})


def literal_pairs(groups):
    return {tuple(sorted(pair)) for group in groups for pair in combinations(group,2)}


def exposure_curve(rank, x, m, outside):
    if not len(rank):
        return []
    x, m = x[rank], m[rank]
    acc_x, acc_m = np.cumsum(x), np.cumsum(m)
    points = {1, 5, 10, 25, 50, 100, 250, 500, 1000, len(m)}
    points |= {int(np.searchsorted(acc_m,p*acc_m[-1])+1) for p in (.001,.01,.05,.1,.25,.5,.75,.9)}
    return [dict(proposals=i, coverage=float(acc_m[i-1]/acc_m[-1]),
                 recovery=ratio(acc_x[i-1],outside), true=int(acc_x[i-1]),
                 exposure=int(acc_m[i-1]), precision=float(acc_x[i-1]/acc_m[i-1]))
            for i in sorted(points) if i<=len(m)]


def overlap_curve(rank, edges):
    used = set()
    accepted = []
    for j in rank:
        a,b = map(int,edges[j])
        if a not in used and b not in used:
            accepted.append(j)
            used.update((a,b))
    return np.asarray(accepted,dtype=np.int64)


def scope_population(job, data, seed_candidates):
    graph = ROOT/job["input_graph"]
    index = data["index"]
    arr = [(index[u],index[v],w) for u,v,w in edge_rows(graph) if u in index and v in index]
    random.Random(31).shuffle(arr)
    unique = {(min(u,v),max(u,v)):w for u,v,w in arr if u!=v}
    sources = {u:src for u,src,_ in vertices(graph)}
    src_num = [sources[u] for u in data["ids"]]
    best = defaultdict(lambda:float("-inf"))
    for (u,v),w in unique.items():
        best[u,src_num[v]] = max(best[u,src_num[v]],w)
        best[v,src_num[u]] = max(best[v,src_num[u]],w)
    retained = [(u,v) for (u,v),w in unique.items()
                if w==best[u,src_num[v]] or w==best[v,src_num[u]]]
    raw = np.asarray(data["raw"])
    f = np.asarray(data["filtered"])
    kept = set(retained)
    require(set(data["ledger"])<=kept,"Ledger outside retained edges")
    removed = sorted(set(unique)-kept)
    a,b,ch = seed_candidates.T
    return {
      "retained_unqueried": sorted(kept-set(data["ledger"])),
      "discarded_original_all": removed,
      "discarded_cross_filtered": [p for p in removed if f[p[0]]!=f[p[1]]],
      "new_retrieval_same_raw": seed_candidates[((ch&3)>0)&((ch&4)==0)&(raw[a]==raw[b]),:2],
      "new_retrieval_disconnected_raw": seed_candidates[raw[a]!=raw[b],:2],
    }


def examples(data, pairs, truth, prob, features):
    a,b = pairs.T
    errors = np.flatnonzero(~truth & (prob>.5))
    order = errors[np.argsort(-prob[errors],kind="stable")][:120]
    model_conflict = errors[np.flatnonzero(features[errors,7]>0)][:15]
    chosen = []
    seen = set()
    for pos in list(order)+list(model_conflict):
        u,v = int(a[pos]),int(b[pos])
        r,t = (data["attributes"][i] for i in (u,v))
        if (r["title"],t["title"]) in seen:
            continue
        seen.add((r["title"],t["title"]))
        chosen.append(dict(score=float(prob[pos]), left={k:r[k][:140] for k in ("title","model","numeric")},
                           right={k:t[k][:140] for k in ("title","model","numeric")},
                           features=dict(zip(FEATURES,features[pos].astype(float).tolist()))))
        if len(chosen)==10:
            break
    return chosen


def one(job, original):
    data = run.load_input(job)
    folder = run.OUT/job["id"]
    path = folder/"evidence.npz"
    meta = read_json(folder/"cache.json")
    require(meta["identity"]==run.identity(job) and file_hash(path)==meta["evidence_sha256"],"Cache identity")
    with np.load(path,allow_pickle=False) as f:
        cache = {k:f[k] for k in f.files}
    atom, raw, filtered = (cache[k] for k in ("fragment_owner","raw_component","filtered_component"))
    require(cache["record_ids"].tolist()==data["ids"],"Record order")
    require(atom.tolist()==data["atom"] and raw.tolist()==data["raw"] and filtered.tolist()==data["filtered"],"Graph alignment")
    require(tuple(cache["feature_names"])==FEATURES,"Feature order")
    truth = gold_for(job)
    labels = np.asarray([truth[u] for u in data["ids"]])
    training = cache["train_pairs"]
    tf, ty = cache["train_features"],cache["train_labels"].astype(bool)
    require(training.tolist()==[list(p) for p in sorted(data["ledger"])],"Training pair order")
    require(ty.tolist()==[bool(data["ledger"][tuple(p)]) for p in training],"Training label alignment")
    require(np.array_equal(ty,labels[training[:,0]]==labels[training[:,1]]),"Ledger truth mismatch")
    require(cache["verifier_classes"].tolist()==[0,1],"Score column convention")
    engine = Evidence(data,run.CONFIG_DATA)
    require(np.allclose(engine.features(training),tf,atol=2e-7,rtol=2e-6),"Training feature replay")
    coef = cache["verifier_coef"].reshape(-1)
    bias = float(cache["verifier_intercept"][0])

    def predict(f):
        return expit(f @ coef + bias)

    scale = np.maximum(tf.std(axis=0),.05)
    normal = tf/scale
    nearest = NearestNeighbors(n_neighbors=6,algorithm="brute",n_jobs=1).fit(normal)
    threshold = float(np.quantile(nearest.kneighbors(normal)[0][:,5],.95))+1e-6
    def support(f):
        return nearest.kneighbors(f/scale,n_neighbors=5)[0][:,4]/threshold
    scores = cache["scores"]
    sample = n_sample(len(scores),4096)
    pairs = cache["pairs"]
    cols = cache["features"]
    require(np.allclose(engine.features(pairs[sample]),cols[sample],atol=2e-7,rtol=2e-6),"Implied feature replay")
    require(np.allclose(predict(cols),scores,atol=2e-12,rtol=2e-12),"Score reconstruction")
    win = cache["fragment_windows"]
    n = len(data["ids"])
    require(win[0,0]==0 and win[-1,1]==len(pairs) and np.array_equal(win[:-1,1],win[1:,0]),"Fragment windows")
    edges = cache["fragment_pairs"]
    m = np.diff(win,axis=1).ravel()
    sizes = np.bincount(atom)
    require(np.array_equal(m,cache["counts"]) and np.array_equal(m,sizes[edges[:,0]]*sizes[edges[:,1]]),"Complete exposure")
    a,b=pairs.T
    key=a.astype(np.int64)*n+b
    require((a<b).all() and len(np.unique(key))==len(key),"Duplicate implied record pairs")
    left,right=np.minimum(atom[a],atom[b]),np.maximum(atom[a],atom[b])
    require(np.array_equal(left,np.repeat(edges[:,0],m)) and np.array_equal(right,np.repeat(edges[:,1],m)),"Implied endpoint error")
    truth_pairs = labels[a]==labels[b]
    xt = np.r_[0,np.cumsum(truth_pairs)]
    x = xt[win[:,1]]-xt[win[:,0]]
    mass = np.add.reduceat(scores,win[:,0])
    q = mass/m
    stored_q = cache["fragment_consistency"]
    require(np.allclose(mass,cache["masses"],rtol=2e-12),"Stored evidence aggregation")
    contradictions = {tuple(p) for p in cache["vetoes"]}
    veto_expected = {tuple(sorted((atom[u],atom[v]))) for (u,v),y in data["ledger"].items() if not y and atom[u]!=atom[v]}
    require(contradictions==veto_expected,"Veto accounting")
    seed_candidates = cache["candidates"]
    c,d,ch=seed_candidates.T
    require((c<d).all() and len(np.unique(c.astype(np.int64)*n+d))==len(c),"Duplicate retrieval pair")
    require((filtered[c]!=filtered[d]).all(),"Candidate scope")
    require(set(zip(c[(ch&4)>0],d[(ch&4)>0]))==set(data["discarded"]),"Discarded link provenance")
    anc = set(zip(np.minimum(atom[c],atom[d]),np.maximum(atom[c],atom[d])))
    require(anc==set(map(tuple,edges))|set(map(tuple,cache["skipped_fragment_pairs"])),"Fragment bank scope")
    truth_retrieved = labels[c]==labels[d]
    eligible = ((stored_q>run.CONFIG_DATA["tau"]) & (2*cache["masses"]>m)
                & (m<=run.CONFIG_DATA["max_group_added_pairs"])
                & np.asarray([tuple(e) not in contradictions for e in edges]))
    ei=np.flatnonzero(eligible)
    ec=int(m[eligible].sum())
    et=int(x[eligible].sum())
    require(ec==original["eligible_implied_pairs"] and et==original["eligible_fragment_tp"],"Gate mismatch")
    require(int(truth_retrieved.sum())==original["retrieved_tp"],"Retrieved TP mismatch")
    require(np.allclose(stored_q,q,rtol=2e-12),"Stored fragment consistency")
    predicted = sum(comb(int(s),2) for s in sizes)
    utility = (2*cache["masses"]-m)/(2*predicted+m)
    rank=ei[np.lexsort((edges[ei,1],edges[ei,0],-utility[ei]))]
    disjoint=overlap_curve(rank,edges)
    by_q=ei[np.lexsort((edges[ei,1],edges[ei,0],-stored_q[ei]))]
    degrees = np.bincount(edges[eligible].ravel(),minlength=len(sizes))
    incident_top = np.flatnonzero(degrees>=np.quantile(degrees,.99))
    has_top_node = np.any(np.isin(edges[eligible],incident_top),axis=1) if degrees.max() else np.zeros(len(ei),bool)
    distributions = {"ledger_in_sample": aggr(ty,predict(tf),tf,np.array([]))}
    for name,ps in scope_population(job,data,seed_candidates).items():
        pairs_all=np.asarray(ps,dtype=np.int32).reshape(-1,2)
        actual=labels[pairs_all[:,0]]==labels[pairs_all[:,1]]
        ii=n_sample(len(ps))
        sample_p=pairs_all[ii]
        sample_f=engine.features(sample_p) if len(ii) else np.empty((0,len(FEATURES)))
        block=aggr(actual[ii],predict(sample_f),sample_f,support(sample_f) if len(ii) else np.array([]))
        distributions[name]={**block,"population_n":len(ps),"population_true":int(actual.sum()),
                             "population_prevalence":ratio(actual.sum(),len(ps))}
    vf, vv=cols[sample], truth_pairs[sample]
    distributions["verified_implied_sample"] = aggr(vv,scores[sample],vf,support(vf))

    motifs = {}
    predicates={"exact_title":vf[:,2]==1,"exact_identifier":vf[:,6]==1,"identifier_conflict":vf[:,7]==1,
                "identifier_missing":vf[:,12]==1,"brand_or_artist_overlap":vf[:,4]>0,
                "description_or_album_overlap":vf[:,5]>0,
                "title_artist_duration":(vf[:,0]>=.75)&(vf[:,4]>=.5)&(vf[:,8]>=.96),
                "exact_title_without_brand":(vf[:,2]==1)&(vf[:,4]==0),
                "track_agreement":vf[:,9]==1}
    for name, mask in predicates.items():
        motifs[name]=dict(n=int(mask.sum()), precision=ratio(vv[mask].sum(),mask.sum()),
                          mean_score=float(scores[sample][mask].mean()) if mask.any() else None)
    row = dict(id=job["id"],dataset=job["dataset"],threshold=job["threshold"],
               source_fields_nonempty={k:sum(bool(v[k].strip()) for v in data["attributes"])
                                       for k in data["attributes"][0]},
               records=n, observed=original["outside"], ledger_size=len(ty), ledger_positive=int(ty.sum()),
               ledger_support_reference=threshold, grouped_ap=meta["verifier"]["cv_ap"],
               retrieved=dict(n=len(c),true=int(truth_retrieved.sum()),precision=float(truth_retrieved.mean())),
               atom_proposals=dict(n=len(anc), verified=len(edges), any_true=int(np.sum(x>0)),
                                   all_true=int(np.sum(x==m)), some_true=int(np.sum((x>0)&(x<m)))),
               verified=dict(exposure=len(scores), true=int(truth_pairs.sum()),
                             precision=float(truth_pairs.mean()), mean_score=float(scores.mean()),
                             ap=float(average_precision_score(truth_pairs,scores)),
                             auc=float(roc_auc_score(truth_pairs,scores))),
               eligible=dict(exposure=ec,true=et,count=len(ei),precision=ratio(et,ec)),
               curves=dict(utility=exposure_curve(rank,x,m,original["outside"]),
                           consistency=exposure_curve(by_q,x,m,original["outside"]),
                           disjoint=exposure_curve(disjoint,x,m,original["outside"])),
               disjoint=dict(n=len(disjoint), true=int(x[disjoint].sum()), exposure=int(m[disjoint].sum()),
                             precision=ratio(x[disjoint].sum(),m[disjoint].sum())),
               overlap=dict(max_fragment_degree=int(degrees.max()),incidence_top_1pct=float(has_top_node.mean()) if ec else 0.0),
               model=dict(intercept=bias,coefficients=dict(zip(FEATURES,coef.tolist()))),
               transfer=distributions,motifs=motifs, sample_false_positives=examples(data,pairs[sample],vv,scores[sample],vf),
               skipped=meta["skipped_fragment_candidates"])
    if job["dataset"]=="musicbrainz":
        bank={tuple(map(int,edge)):Link(float(e),int(k),float(f)) for edge,e,k,f in zip(edges,cache["masses"],m,stored_q)}
        # No diagnostic result or gold is supplied to frozen inference.
        clusters, history, rejected = recover(sizes.tolist(),bank,{tuple(map(int,e)) for e in contradictions},"f1",run.CONFIG_DATA,lambda _:None)
        partition=[[u for i in group for u in data["groups"][i]] for group in clusters]
        metrics=audit_arm(data,partition,history,truth,original,bank)
        gold_sets=defaultdict(list)
        for u,y in truth.items():
            gold_sets[y].append(u)
        pred_set, true_set=literal_pairs(partition),literal_pairs(gold_sets.values())
        require(len(pred_set&true_set)==metrics["tp"] and len(pred_set-true_set)==metrics["fp"]
                and len(true_set-pred_set)==metrics["fn"],"Replay independent metric mismatch")
        row["frozen_musicbrainz_replay"]=dict(v1=measure(data["groups"],truth), v2=metrics, rejections=rejected)
        # Memberships and trace are diagnostic and cannot satisfy campaign checkpoints.
        run.save(DEST.parent/"v2_diagnostic_replays"/f"{job['id']}.json",
                 dict(partition=partition,history=history,**row["frozen_musicbrainz_replay"]))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job")
    args=parser.parse_args()
    baseline=read_json(run.OUT/"feasibility_summary.json")
    old={r["id"]:r for r in baseline["rows"]}
    rows=[]
    for job in jobs():
        if args.job and job["id"]!=args.job:
            continue
        rows.append(one(job,old[job["id"]]))
        print(job["id"],rows[-1]["eligible"]["precision"],flush=True)
    if args.job:
        run.save(DEST.with_name(f"{DEST.stem}_{args.job}.json"),rows[0])
    else:
        recalculated=float(np.mean([r["eligible"]["precision"] or 0 for r in rows]))
        require(np.isclose(recalculated,baseline["mean_eligible_pool_pair_precision"],atol=1e-12),"Gate macro mean mismatch")
        run.save(DEST,dict(gate_macro=recalculated,pooled=ratio(sum(r["eligible"]["true"] for r in rows),
               sum(r["eligible"]["exposure"] for r in rows)),rows=rows,
               verifier_refits=0,graphcr_refits=0,oracle_calls=0,replay_arm="f1",replay_corpus="musicbrainz",
               audit_source_sha256=file_hash(Path(__file__))))


if __name__=="__main__":
    main()



