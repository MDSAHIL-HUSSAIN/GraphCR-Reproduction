"""Summarize the shared verifier against frozen V1 and the earlier V2.1 arm."""
import argparse
from collections import defaultdict
from statistics import mean

from experiment import HERE, MODES, OUT, PROTOCOL, run, source_identity
from inputs import file_hash, jobs, read_json


def summarize(out):
    all_modes = {}
    for mode in MODES:
        variants = defaultdict(list)
        rows = []
        for job in jobs():
            path = out/mode/job["id"]/"result.json"
            if not path.is_file():
                continue
            result = read_json(path)
            if (result["identity"]["source"] != source_identity()
                    or result["identity"]["frozen"] != run.identity(job)
                    or result["seed"] != 31
                    or any(file_hash(path.parent/name) != sha for name, sha in result["files"].items())):
                raise ValueError(f"Stale or corrupt result {path}")
            stats = result["arms"]["f1"]
            old_path = HERE.parent/"v2_verifier/development"/job["id"]/"result.json"
            old = read_json(old_path)["arms"]["C"]["metrics"]["f1"]
            variants[job["dataset"]].append(stats["gain_pp"])
            rows.append(dict(id=job["id"], dataset=job["dataset"], **stats, v21_f1=old,
                             v1_f1=result["diagnostics"]["baseline"]["v1"]["f1"],
                             retrieval_recall=result["diagnostics"]["retrieval_recall"],
                             runtime_seconds=result["seconds"], peak_ram_bytes=result["peak_ram_bytes"]))
        if not rows:
            continue
        dataset_gain = {key:mean(v) for key, v in sorted(variants.items())}
        products = [r for r in rows if r["dataset"] != "musicbrainz"]
        music = [r for r in rows if r["dataset"] == "musicbrainz"]
        result = dict(completed=len(rows), per_graph=rows, dataset_gain_pp=dataset_gain,
                      macro_f1=mean(r["f1"] for r in rows), macro_gain_pp=mean(r["gain_pp"] for r in rows))
        result["product_gain_pp"] = mean(r["gain_pp"] for r in products) if products else None
        result["musicbrainz_change_vs_v21_pp"] = mean(100*(r["f1"]-r["v21_f1"]) for r in music) if music else None
        if len(rows) == 13:
            p = PROTOCOL["local_gate"]
            checks = dict(macro=result["macro_gain_pp"] >= p["macro_gain_pp"],
                          products=result["product_gain_pp"] >= p["product_gain_pp"],
                          product_variants=sum(g > 0 for d, g in dataset_gain.items()
                                               if d != "musicbrainz") >= p["improving_product_variants"],
                          worst_graph=min(r["gain_pp"] for r in rows) >= p["worst_graph_pp"],
                          music=result["musicbrainz_change_vs_v21_pp"] >= -p["musicbrainz_loss_pp"],
                          exposure=all(not r["harmful_large_merges"] and
                              r["largest_recovered_cluster"] < p["oversized_cluster"] for r in rows))
            result.update(gate=checks, continuation=all(checks.values()),
                          improved_all_variants=all(g > 0 for g in dataset_gain.values()))
        all_modes[mode] = result
    run.save(out/"summary.json", all_modes)
    for mode, result in all_modes.items():
        print(f"{mode}: {result['completed']}/13, F1 {result['macro_f1']:.4%}, "
              f"gain {result['macro_gain_pp']:+.4f} pp, gate {result.get('continuation', 'pending')}")
        for dataset, gain in result["dataset_gain_pp"].items():
            print(f"  {dataset}: {gain:+.4f} pp")
    return all_modes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=type(OUT), default=OUT)
    summarize(parser.parse_args().out)

