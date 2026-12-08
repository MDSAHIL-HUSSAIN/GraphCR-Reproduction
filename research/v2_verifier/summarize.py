"""Independent development summary and the preregistered continuation decision."""
import csv
from statistics import mean

from local import HERE, OUT, PROTOCOL, provenance, run
from inputs import ROOT, file_hash, jobs, read_json

REPORT=ROOT/"research/reports/GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.md"


def main():
    frozen=read_json(HERE/"FROZEN_DEVELOPMENT_PROTOCOL.json")
    if frozen["source"]!=provenance() or frozen["frozen_recovery"]!=run.code_hash():
        raise ValueError("Evaluator differs from pre-run protocol")
    rows=[]
    for job in jobs():
        folder=OUT/job["id"]
        row=read_json(folder/"result.json")
        if row["identity"]["source"]!=frozen["source"] or row["identity"]["frozen"]!=run.identity(job):
            raise ValueError("Result manifest mismatch")
        if file_hash(folder/"partitions.npz")!=row["membership_sha256"] or row["oracle_queries"]!=0:
            raise ValueError("Membership checksum or budget mismatch")
        row["attribute_audit"]=read_json(folder/"attribute_audit.json")
        rows.append(row)
    gains={arm:mean(r["arms"][arm]["metrics"]["gain_pp"] for r in rows) for arm in PROTOCOL["arms"]}
    base_f1=mean(r["baseline"]["v1"]["f1"] for r in rows)
    products=[r for r in rows if r["dataset"]!="musicbrainz"]
    music=[r for r in rows if r["dataset"]=="musicbrainz"]
    def gain_for(r,a):
        return r["arms"][a]["metrics"]["gain_pp"]
    datasets={ds:{a:mean(gain_for(r,a) for r in rows if r["dataset"]==ds)
                  for a in PROTOCOL["arms"]} for ds in sorted({r["dataset"] for r in rows})}
    product_gain=mean(gain_for(r,"C") for r in products)
    supported_products=sum(vals["C"]>0 for ds,vals in datasets.items() if ds!="musicbrainz")
    minimum=min(gain_for(r,"C") for r in rows)
    music_delta=mean(gain_for(r,"C")-gain_for(r,"A") for r in music)
    large=sum(r["arms"]["C"]["harmful_large_merges"] for r in rows)
    max_cluster=max(r["arms"]["C"]["metrics"]["largest_recovered_cluster"] for r in rows)
    checks=dict(mean_gain=gains["C"]>=PROTOCOL["min_macro_gain_pp"],
                product_gain=product_gain>=PROTOCOL["min_product_macro_gain_pp"],
                product_coverage=supported_products>=PROTOCOL["min_product_variants_improved"],
                minimum_graph_gain=minimum>=-PROTOCOL["max_single_graph_loss_pp"],
                music_noninferiority=music_delta>=-PROTOCOL["max_musicbrainz_loss_vs_A_pp"],
                exposure_risk=large==0 and max_cluster<PROTOCOL["pathological_cluster_min_size"])
    passed=all(checks.values())
    stats=dict(gate_passed=passed, checks=checks,gains_pp=gains,dataset_gain_pp=datasets,
               product_C_gain_pp=product_gain,product_variants_improved=supported_products,
               music_C_minus_A_pp=music_delta, smallest_C_gain_pp=minimum, max_C_cluster=max_cluster,
               harmful_high_exposure_C_merges=large, v1_f1=base_f1,rows=rows,
               worker_seconds=sum(r["seconds"] for r in rows),
               peak_ram_bytes=max(r["peak_ram_bytes"] for r in rows),
               protocol=frozen, oracle_queries=0, original_graphcr_retrains=0)
    run.save(REPORT.with_suffix(".json"),stats)
    flat=[]
    for row in rows:
        for arm,r in row["arms"].items():
            flat.append(dict(id=row["id"],dataset=row["dataset"],threshold=row["threshold"],verifier_arm=arm,
                             attributed_work_seconds=row["seconds"],peak_worker_ram_bytes=row["peak_ram_bytes"],
                             oracle_queries=0, **r["metrics"],
                             **{k:r[k] for k in ("retrieved_precision","eligible_precision","top25_precision",
                               "disjoint_precision","support_coverage","abstention_rate","true_abstained",
                               "false_positive_scores_suppressed","recovery_seconds")}))
    with run.atomic_file(REPORT.with_suffix(".csv")) as temp, temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines=["# GraphCR V2.1 controlled verifier evaluation","",
           f"**Continuation decision** {'pass' if passed else 'no-go'}. All 39 seed‑31 verifier-arm partitions were "
           "independently scored on 13 complete configurations. All three arms used the same static retrieval "
           "anchors, verification windows, frozen V1 fragments, purchased ledger and unchanged F1-aware recovery. "
           "These are development results on known benchmarks.","",
           "A reuses the original scores. B changes field-name canonicalization only. C adds typed catalogue "
           "comparisons and zero-evidence abstention on products, and explicitly retains the native structured "
           "MusicBrainz verifier. Native MusicBrainz features use only title, artist, album, track number and "
           "duration. V2 checked the raw vertex hashes against the official vendored dataset. The saved A replay "
           "memberships reproduced the previous MusicBrainz scores. Identical results reused the same memberships.","",
           "| Arm | Macro graph F1 | Gain vs V1 |","|---|---:|---:|",
           f"| V1 | {base_f1:.4%} | — |"]
    for a in PROTOCOL["arms"]:
        lines.append(f"| {a} | {base_f1+gains[a]/100:.4%} | {gains[a]:+.4f} pp |")
    lines += ["","| Dataset | A gain | B gain | C gain |","|---|---:|---:|---:|"]
    for ds,d in datasets.items():
        lines.append(f"| {ds} | {d['A']:+.4f} pp | {d['B']:+.4f} pp | {d['C']:+.4f} pp |")
    lines += ["","## Per-graph results","",
              "| Graph | V1 F1 | A F1 | B F1 | C F1 | Added TP C | Added FP C | C support |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        a,b,c=[row["arms"][k] for k in PROTOCOL["arms"]]
        lines.append(f"| {row['id']} | {row['baseline']['v1']['f1']:.3%} | {a['metrics']['f1']:.3%} | "
                     f"{b['metrics']['f1']:.3%} | {c['metrics']['f1']:.3%} | {c['metrics']['added_tp']:,} | "
                     f"{c['metrics']['added_fp']:,} | {c['support_coverage']:.2%} |")
    lines += ["","## Continuation criteria","",
              f"C's product-only mean gain was {product_gain:+.4f} pp, across {supported_products} improving "
              f"product variants. Its worst graph delta was {minimum:+.4f} pp. Mean MusicBrainz change relative "
              f"to A was {music_delta:+.4f} pp. The largest recovered cluster had {max_cluster} records, and "
              f"{large} merges met the preregistered harmful high-exposure definition.",""]
    for k,v in checks.items():
        lines.append(f"- {'Pass' if v else 'Fail'} · {k.replace('_',' ')}")
    lines += ["","## Scope and limitations","",
              "Support is measured relative to the selected purchased ledger and catalogue anchors. This is an "
              "abstention heuristic. The model's retained scores are not calibrated probabilities on disconnected pairs. "
              "The JSON separates discarded-edge, same-raw-component and disconnected evidence. It also records "
              "what abstention suppressed at record-pair and initially eligible fragment-pair levels. Suppressed "
              "positive scores are not equivalent to avoided accepted merges. Pair precision can be undefined for empty pools.","",
              "Source fields, exact candidate IDs and candidate exposure budgets were held fixed for the verifier comparison. "
              "The confirmed WDC lowercase-key bug was repaired in B and C. WDC uses the fixed reconstructed "
              "input and 1,000 upstream supervised labels, with gold-conditioned input eligibility. All arms share "
              "2,000 downstream purchased labels and no new oracle queries. Raw attributes extend the original paper's task.","",
              f"The experiment used {stats['worker_seconds']:.1f} summed worker seconds and at most "
              f"{stats['peak_ram_bytes']/2**20:.1f} MiB peak resident memory per worker. It did not retrain "
              "GraphCR or V1. The tested verifier change alone cannot demonstrate that F1 normalization outperforms "
              "signed utility, fragment consistency or average linkage. The earlier failed feasibility gate remains archived.","",
              "[Per-graph metrics CSV](GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.csv) · "
              "[Evidence, overlap and recovery curves](GRAPHCR_V2_VERIFIER_CONTROLLED_EVALUATION.json)",""]
    with run.atomic_file(REPORT) as temp:
        temp.write_text("\n".join(lines),encoding="utf-8")
    print({k:stats[k] for k in ("gate_passed","checks","gains_pp","product_C_gain_pp","dataset_gain_pp")})


if __name__=="__main__":
    main()

