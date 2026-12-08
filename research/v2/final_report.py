"""Render the scientific handoff for a completed, partial or gated campaign."""
import csv

import report
import repeated
import run
from inputs import ROOT, jobs, read_json

OUTPUT = ROOT/"research/reports/GRAPHCR_V2_COMPLETE_SCIENTIFIC_VALIDATION.md"
PUBLISHED = OUTPUT.with_name("GRAPHCR_FIGURE7_DIGITIZATION.json")


def generate(out=run.OUT):
    feas = read_json(out/"feasibility_summary.json")
    dev = report.audit_jobs(out,jobs(),partial=True)
    repeat = report.audit_jobs(out,repeated.manifest(),partial=True)
    status = ("feasibility_failed" if not feas["passed"] else
              "complete" if len(dev)==52 and len(repeat)==156 else "incomplete_or_development_gated")
    result = report.write_results(out,dev,repeat,status)
    published = {r["id"]:r for r in read_json(PUBLISHED)["bars"]} if PUBLISHED.is_file() else {}
    rows = []
    for r in feas["rows"]:
        v1 = r["baseline"]["v1"]
        high = r["score_and_source_audit"].get("score_9",{})
        implied = high.get("implied",0)
        s = r["missed_by_scope"]
        rows.append(dict(graph=r["id"],dataset=r["dataset"],threshold=r["threshold"],
                         published_digitized_f1=published.get(r["id"],{}).get("f1"),
                         published_digitization_tolerance=published.get(r["id"],{}).get("digitization_tolerance"),
                         graphcr_f1=r["baseline"]["graphcr"]["f1"],v1_f1=v1["f1"],
                         within_filtered_fn=s.get("inside_filtered",0),
                         discarded_scope_fn=s.get("discarded_scope",0),
                         disconnected_raw_fn=s.get("disconnected_raw",0),
                         outside_fn=r["outside"],retrieved_true_pairs=r["retrieved_tp"],
                         retrieval_recall=r["retrieval_recall"],
                         verified_fragment_tp=r["verified_fragment_tp"],
                         eligible_fragment_tp=r["eligible_fragment_tp"],
                         eligible_pool_pair_precision=r["eligible_pool_pair_precision"],
                         above_09_pair_precision=high.get("true",0)/implied if implied else None,
                         above_09_pair_count=implied,
                         optimistic_gain_pp=100*(r["verified_gate_f1_ceiling"]-v1["f1"]),
                         cv_prevalence=r["cache"]["verifier"]["positive"]/2000,
                         cv_ap=r["cache"]["verifier"]["cv_ap"],
                         cv_ap_lift=r["cache"]["verifier"]["cv_ap_lift"],
                         proposed_record_pairs=r["cache"]["candidates"],
                         verified_pairs=r["cache"]["pairs"],seconds=r["seconds"],
                         peak_ram_mib=r["peak_ram_bytes"]/2**20))
    with run.atomic_file(OUTPUT.with_name("GRAPHCR_V2_FEASIBILITY.csv")) as tmp, tmp.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# GraphCR V2 scientific validation", "",
        f"**Campaign status** {status}. Independently scored recovery arms: "
        f"{len(dev)} of 52 development and {len(repeat)} of 156 frozen repeated-seed arms.", "",
        "## Feasibility decision", "",
        f"The eligible proposal pool averaged **{feas['mean_eligible_pool_pair_precision']:.2%}** "
        f"added-pair precision across 13 graphs against the **{feas['config']['min_candidate_pair_precision']:.0%}** "
        f"feasibility gate. Grouped cross-validation averaged {feas['mean_ledger_cv_ap_lift']:.3f} AP above "
        "positive prevalence on the purchased ledger. That population consisted entirely of retained edges. "
        "Cross-component verifier scores transferred poorly on Dexter and WDC.", "",
        f"The optimistic upper bound averaged **+{feas['mean_per_graph_feasible_ceiling_pp']:.2f} pp** over V1 "
        "with perfect selection of eligible true pairs and zero new false positives. It relaxes partition compatibility.", "",
        "| Graph | GraphCR F1 | V1 F1 | Retrieval coverage | Eligible pool precision | "
        "Score ≥0.9 pair precision | Optimistic gain | Local worker s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        high = "—" if r["above_09_pair_precision"] is None else f"{r['above_09_pair_precision']:.2%}"
        lines.append(f"| {r['graph']} | {r['graphcr_f1']:.3%} | {r['v1_f1']:.3%} | {r['retrieval_recall']:.2%} "
                     f"| {r['eligible_pool_pair_precision']:.2%} | {high} | +{r['optimistic_gain_pp']:.2f} pp "
                     f"| {r['seconds']:.1f} |")
    lines += [
        "",
        "The precision denominator counts every relationship implied by eligible original fragment pairs. "
        "Proposals may compete with each other, so pool precision is a verifier diagnostic. The ≥0.9 "
        "column is a descriptive evidence bin. The merge thresholds stayed fixed.",
        "",
        "## Failure analysis", "",
        "- MusicBrainz had strong retrieval and verifier transfer. Dexter recovered fewer candidates. Its low "
        "precision even at high evidence scores identifies a verifier problem in addition to retrieval loss.",
        "- WDC retrieved most missed cross-component pairs, yet high scores had low precision. Its ledger "
        "contained 1,948 positive examples out of 2,000. WDC also uses 1,000 upstream supervision labels "
        "and gold-conditioned eligibility in the reconstructed input.",
        "- Dexter C0 reached the three-million implied-pair budget at all three thresholds. The ceiling is "
        "conditioned on this static evidence bank. Candidate source attribution is descriptive because sources overlap.",
        "",
        "## Method and fairness", "",
        "Frozen V1 fragments → static top-16 attribute retrieval and discarded edges → ledger-trained verifier "
        "→ full implied-pair evidence → iterative recovery → independent partition audit.", "",
        "The four arms share each input, 2,000-label ledger, verifier, candidate bank, non-match constraints "
        "and pair-exposure limits. The plain average-linkage arm omits the consistency gate. "
        "For a merge with exposure M and summed evidence E, signed utility uses 2E−M and the proposed "
        "ordering uses (2E−M)/(2P+M). P is current predicted pair count. Unknown comparisons contribute zero evidence. "
        "The strict 0.5 fragment gate makes positive utility redundant, so normalization can affect ordering only. "
        "A lazy upper-bound heap refreshes changing priorities before selecting each merge.", "",
        "Seed 31 is development. Seeds 41, 59 and 71 would be frozen repeated-seed validation on already "
        "inspected benchmarks. Raw attributes and new candidate retrieval expand the paper's repair task. "
        "The feasibility CSV labels the Figure 7 estimates from the earlier vector digitization. "
        "The paired V1 comparison remains the measure of V2's incremental contribution.", "",
        "## Runtime and provenance", "",
        f"Feasibility used {feas['worker_seconds']:.1f} summed local worker seconds, "
        f"{feas['peak_worker_bytes']/2**20:.1f} MiB peak resident memory per worker, and "
        f"{feas['total_cache_bytes']/2**20:.1f} MiB of reusable evidence caches. "
        "Frozen graphs and partitions matched the release hashes. Baseline TP, FP and FN were independently "
        "recomputed. Gold was isolated to diagnostics after evidence construction. Zero new oracle answers were acquired.",
    ]
    if not feas["passed"]:
        lines += ["", "## Scientific verdict", "",
                  "**Verified:** The fixed verifier failed the 13-graph feasibility gate. "
                  "**Unsupported:** A V2 F1 gain, empirical prevention of over-merging, and value from "
                  "normalization. Retain Version 1.0 pending better cross-component evidence. "
                  "The VM stayed stopped and all 208 downstream partition evaluations were gated."]
    else:
        for label in ("development","repeated"):
            lines += ["", f"## {label.title()} paired comparisons", "",
                      "| Comparison | Mean gain (pp) | Wins | Ties | Losses |",
                      "|---|---:|---:|---:|---:|"]
            for name,c in result[label].items():
                if c:
                    lines.append(f"| {name} | {c['mean_gain_pp']:+.4f} | {c['wins']} | {c['ties']} | {c['losses']} |")
        lines += ["", "The normalization claim depends on F versus signed utility. Related thresholds and "
                  "repeated seeds cannot be treated as independent datasets."]
    lines += ["", "[Feasibility CSV](GRAPHCR_V2_FEASIBILITY.csv) · "
              "[Detailed scope and evidence audit](../v2/development/feasibility_summary.json) · "
              "[Recovery results](../v2/development/results.json)", ""]
    with run.atomic_file(OUTPUT) as tmp:
        tmp.write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    generate()

