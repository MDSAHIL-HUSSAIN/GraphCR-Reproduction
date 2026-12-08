"""Audit the saved partitions and write paired scientific comparisons."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
from statistics import mean, stdev

from worker import HERE, baseline, frozen_inputs, graph_directory, load, save
from reports.audit_partition_refinement import dataset_files
from run_confirmation import validate_index, load_gzip
from run_experiments import pair_metrics


def group(rows):
    gains = [100*(r["robust"]["f1"]-r["baseline"]["robust"]["f1"]) for r in rows]
    return dict(n=len(rows), gain_pp=mean(gains), sd_pp=stdev(gains) if len(gains)>1 else 0.,
                wins=sum(x>0 for x in gains),ties=sum(x==0 for x in gains),losses=sum(x<0 for x in gains),
                worst=min(rows,key=lambda r:r["robust"]["f1"]-r["baseline"]["robust"]["f1"])["id"],
                baseline_f1=mean(r["baseline"]["robust"]["f1"] for r in rows),
                replacement_f1=mean(r["robust"]["f1"] for r in rows),
                graphcr_baseline_f1=mean(r["baseline"]["graphcr"]["f1"] for r in rows),
                graphcr_replacement_f1=mean(r["graphcr"]["f1"] for r in rows))


def audit(refs,bundle,out):
    manifest,frozen = frozen_inputs(refs,bundle)
    kinds = tuple(load(HERE/"protocol.json")["models"])
    gold, errors, missing, rows, groups = {},{},{},[],defaultdict(list)
    shared = defaultdict(set)
    for item in manifest["jobs"]:
        name = item["id"]
        ref = baseline(refs,manifest,name)
        job = ref["job"]
        graph = job["input_graph"]
        if graph not in gold:
            gold[graph], *_ = dataset_files(graph_directory(job,refs), item["seed"])
        for kind in kinds:
            path = out/name/kind
            key = f"{name}/{kind}"
            if not path.exists():
                missing[key] = "No complete artifact receipt"
                continue
            try:
                validate_index(path,frozen)
                row = load(path/"result.json")
                for label,file in (("graphcr","graphcr.json.gz"),("robust","v1.json.gz")):
                    partition = load_gzip(path/file)
                    all_records = [r for cluster in partition for r in cluster]
                    if len(all_records)!=len(gold[graph]) or set(all_records)!=gold[graph].keys():
                        raise ValueError("Incomplete or duplicated record coverage")
                    if pair_metrics(partition,gold[graph]) != row[label]:
                        raise ValueError(f"Independent metric mismatch: {label}")
                training = load_gzip(path/"training.json.gz")
                if (training["ledger"] != ref["ledger"] or row["oracle_labels"] != 2000 or row["new_queries"]
                        or row["baseline"] != ref["arms"] or row["model"] != kind):
                    raise ValueError("Original supervision, comparator or classifier mismatch")
                ledger = {(u,v):y for u,v,y in ref["ledger"]}
                if any(y != ledger[u,v] or bool(y) != (gold[graph][u]==gold[graph][v])
                       for _,(u,v),y in training["rows"]):
                    raise ValueError("Training sample uses unauthorized or incorrect supervision")
                shared[name].add(row["feature_sha256"])
                rows.append(row)
                for suffix in ("all",f"seed_{row['seed']}",row["dataset"],name.rsplit("_",1)[0]):
                    groups[kind,suffix].append(row)
                if row["seed"] != 31:
                    groups[kind,"repeated_seeds"].append(row)
            except Exception as exc:
                errors[key] = str(exc)
    if any(len(v)>1 for v in shared.values()):
        errors["features"] = "Arms differ in feature hashes"
    report = {f"{model}/{name}":group(rows) for (model,name),rows in groups.items()}
    complete = len(rows)==156 and not errors
    save(out/"scientific_report.json",dict(status="complete" if complete else "partial",
         validated_experiments=len(rows),validated_partitions=2*len(rows),errors=errors,missing=missing,
         groups=report,results=rows,freeze=frozen,methodology="Original fixed RF-selected oracle ledger; "
         "seed 31 development and three known-benchmark repeated seeds. WDC uses 1,000 upstream supervised pairs "
         "and gold-conditioned eligibility. Edge diagnostic population is unqueried retained edges."))
    if rows:
        flat = []
        for row in rows:
            entry = {k:row[k] for k in ("id","dataset","threshold","seed","model","supervised_rows","oracle_labels",
                     "new_queries","feature_seconds","fit_seconds","inference_resolution_seconds","refine_seconds",
                     "peak_worker_bytes")}
            for subset, m in (("graphcr",row["graphcr"]),("graphcr_v1",row["robust"]),
                              ("rf_graphcr",row["baseline"]["graphcr"]),("rf_graphcr_v1",row["baseline"]["robust"])):
                entry.update({f"{subset}_{key}":value for key,value in m.items()})
            entry["gain_over_rf_v1_pp"] = 100*(row["robust"]["f1"]-row["baseline"]["robust"]["f1"])
            flat.append(entry)
        temp = out/"comparison.csv.tmp"
        with temp.open("w",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        os.replace(temp,out/"comparison.csv")
    print(f"Validated {len(rows)}/156 experiments and {2*len(rows)}/312 partitions. "
          f"{len(missing)} missing, {len(errors)} invalid.",flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("refs","bundle","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    raise SystemExit(audit(args.refs,args.bundle,args.out))
