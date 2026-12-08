import csv
import json
from collections import Counter
from math import comb, isclose
from pathlib import Path
from statistics import mean

run = Path("research/refinement_runs")
manifest = json.loads((run / "manifest.json").read_text())
if not (run / "last_invocation.json").exists():
    raise SystemExit("Coordinator exited before saving the campaign status. See coordinator.err.log.")
invocation = json.loads((run / "last_invocation.json").read_text())
assert len(manifest) == 13 and invocation["requested"] == [j["id"] for j in manifest]
assert len({j["dataset"] for j in manifest}) == 5
from run_partition_refinement import ROOT
from graphCR.data.test_data import famer_constant, reader
published = {(r["dataset"], float(r["threshold"])): float(r["published_f1"]) for r in csv.DictReader(Path("research/results/published_graphcr_reference.csv").open())}
metrics = []
print("job graphcr single robust robust_delta labels largest_clusters seconds")
for job in manifest:
    jid = job["id"]
    if jid in invocation["failed"]:
        print("FAILED", jid)
        continue
    score = json.loads((run / "raw" / f"{jid}.json").read_text())
    artifact = json.loads((run / "raw" / f"{jid}.artifacts.json").read_text())
    assert score["status"] == "completed"
    assert score["config_hash"] == artifact["config_hash"] == job["config_hash"]
    entities, graphs, clusters = reader.read_data(str(ROOT / job["input_graph"]), 0)
    gold = {u: e.properties[famer_constant.REC_ID] for u, e in entities.items()}
    del entities, graphs, clusters
    pairs = artifact["queried_labels"]
    assert len({tuple(sorted((u,v))) for u,v,y in pairs}) == score["labels_used"] == len(pairs) <= job["config"]["labeling_budget"]
    assert all(u != v and y == int(gold[u] == gold[v]) for u,v,y in pairs)
    assert score["refinement_oracle_queries"] == 0
    true_pairs = sum(comb(n,2) for n in Counter(gold.values()).values())
    f1s, largest = [], []
    for arm in ("graphcr", "single_model", "robust"):
        parts = artifact["partitions"][arm]
        assigned = [u for group in parts for u in group]
        assert len(assigned) == len(gold) == score["records"] and set(assigned) == set(gold)
        pred_pairs = sum(comb(len(group),2) for group in parts)
        tp = sum(comb(n,2) for group in parts for n in Counter(gold[u] for u in group).values())
        f1 = 2 * tp / (pred_pairs + true_pairs) if pred_pairs + true_pairs else 0
        row = score["arms"][arm]
        assert (tp, pred_pairs-tp, true_pairs-tp) == (row["tp"], row["fp"], row["fn"])
        assert isclose(f1, row["f1"], abs_tol=1e-12)
        f1s.append(f1)
        largest.append(max(map(len, parts)))
    metrics.append((jid, *f1s, published[job["dataset"], float(job["threshold"])], score["arms"]))
    print(jid, *(f"{f:.6f}" for f in f1s), f"{f1s[2]-f1s[0]:+.6f}", len(pairs), largest, round(score["runtime_seconds"],1), flush=True)
print("Completed",len(metrics))
if metrics:
    print("MEAN graphcr/single/robust/published:", *(round(mean(m[i] for m in metrics), 8) for i in range(1,5)))
    for idx, arm in ((1,"graphcr"),(2,"single_model"),(3,"robust")):
        diff = [m[idx]-m[1] for m in metrics]
        tp, fp, fn = (sum(m[5][arm][k] for m in metrics) for k in ("tp","fp","fn"))
        print(arm, "wins/ties/losses", *(sum(cond(d) for d in diff) for cond in (lambda d:d>1e-12, lambda d:abs(d)<=1e-12, lambda d:d< -1e-12)), "tp/fp/fn", tp, fp, fn)

