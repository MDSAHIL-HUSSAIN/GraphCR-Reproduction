
"""Read-only audit of seed-31 GraphCR refinement artifacts. Run from project root."""
import csv
import hashlib
import itertools
import json
import math
import platform
import random
import re
import statistics
from collections import Counter, defaultdict
from zipfile import ZipFile
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path.cwd()
RUN = ROOT / "research/refinement_runs"
OUT = ROOT / "research/reports"
ARMS = ("graphcr", "single_model", "robust")
SOURCE = ROOT / "research"
BENCH = ROOT / "data"
REPORT_KEYS = ("tp", "fp", "fn", "precision", "recall", "f1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stable_hash(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def files(path):
    return sorted(path.iterdir()) if path.is_dir() else [path]


def dataset_files(folder, seed):
    records, sources, edges = {}, {}, []
    if (folder / "vertices.json").exists():
        for line in (folder / "vertices.json").open(encoding="utf-8"):
            row = json.loads(line)
            uid, props = row["id"], row["data"]
            assert uid not in records
            records[uid], sources[uid] = props["recId"], props["srcId"]
        for line in (folder / "edges.json").open(encoding="utf-8"):
            row = json.loads(line)
            edges.append((row["source"], row["target"], float(row["data"]["value"])))
    else:
        with (folder / "metadata.csv").open(encoding="utf-8", newline="") as stream:
            positions = {row[1]: next(i for i, k in enumerate(row[2].split(","))
                                     if k.split(":")[0] == "gtId")
                         for row in csv.reader(stream, delimiter=";") if row[0] == "v"}
        for path in files(folder / "vertices.csv"):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    uid, _, source, properties, *_ = re.split(r"(?<!\\);", line)
                    assert uid not in records
                    records[uid] = re.split(r"(?<!\\)\|", properties)[positions[source]]
                    sources[uid] = source
        for path in files(folder / "edges.csv"):
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.reader(stream, delimiter=";"):
                    edges.append((row[2], row[3], float(row[5])))
    assert all(value is not None and str(value).strip() for value in records.values())
    outside = sum(u not in records or v not in records for u, v, _ in edges)
    # No-noise reader still shuffles rows; the final row supplies a duplicate edge's score.
    random.Random(seed).shuffle(edges)
    weights, conflicts = {}, set()
    for u, v, w in edges:
        if u not in records or v not in records:
            continue
        pair = min(u, v), max(u, v)
        if pair in weights and weights[pair] != w:
            conflicts.add(pair)
        weights[pair] = w
    return records, sources, weights, len(edges), outside, len(conflicts)


def components(nodes, edges):
    parent = dict.fromkeys(nodes)
    for u in parent:
        parent[u] = u

    def root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for u, v in edges:
        a, b = root(u), root(v)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {u: root(u) for u in parent}


def filter_scope(records, sources, edge_weights):
    best = defaultdict(lambda: -math.inf)
    for (u, v), w in edge_weights.items():
        best[u, sources[v]] = max(w, best[u, sources[v]])
        best[v, sources[u]] = max(w, best[v, sources[u]])
    kept = {pair for pair, w in edge_weights.items() if (
        w == best[pair[0], sources[pair[1]]] or w == best[pair[1], sources[pair[0]]])}
    return kept, components(records, kept)


def pairs(groups):
    return {pair for group in groups for pair in itertools.combinations(sorted(group), 2)}


def gold_pairs(records):
    groups = defaultdict(list)
    for node, entity in records.items():
        groups[entity].append(node)
    return pairs(groups.values())


def measure(pred, gold, excluded=frozenset()):
    tp = len((pred & gold) - excluded)
    fp = len((pred - gold) - excluded)
    fn = len((gold - pred) - excluded)
    return counts_to_metrics(tp, fp, fn)


def counts_to_metrics(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f)


def pair_diagnostics(base, refined, gold):
    removed, added = base - refined, refined - base
    return dict(added_tp=len(added & gold), removed_tp=len(removed & gold),
                added_fp=len(added - gold), removed_fp=len(removed - gold))


def score_replacements(groups, seen, gold, region, baseline, refined, logs):
    ls = defaultdict(list)
    for edit in logs:
        ls[edit["region"]].append(edit)
    base_groups, new_groups = defaultdict(list), defaultdict(list)
    for group in groups[baseline]:
        base_groups[region[group[0]]].append(group)
    for group in groups[refined]:
        new_groups[region[group[0]]].append(group)
    before = measure(seen[baseline], gold)
    effects = []
    for key, original in base_groups.items():
        updated = new_groups[key]
        old, new = pairs(original), pairs(updated)
        if old == new:
            continue
        diag = pair_diagnostics(old, new, gold)
        dt = diag["added_tp"] - diag["removed_tp"]
        df = diag["added_fp"] - diag["removed_fp"]
        f = counts_to_metrics(before["tp"] + dt, before["fp"] + df, before["fn"] - dt)["f1"]
        split = any(len({new_id for u in g for new_id, new_group in enumerate(updated)
                         if u in new_group}) > 1 for g in original)
        merge = any(len({old_id for u in g for old_id, old_group in enumerate(original)
                         if u in old_group}) > 1 for g in updated)
        effects.append(dict(region=key, records=sum(map(len, original)), before=len(original),
                            after=len(updated), type=("reassignment" if split and merge
                            else "split" if split else "merge"), standalone_delta=f-before["f1"],
                            **diag, log_count=len(ls[key]),
                            sizes_before=sorted(map(len, original), reverse=True),
                            sizes_after=sorted(map(len, updated), reverse=True)))
    return sorted(effects, key=lambda e: e["standalone_delta"])


def f_delta(a, b):
    return a["f1"] - b["f1"]


def pooled(scores):
    return counts_to_metrics(*(sum(s[key] for s in scores) for key in ("tp", "fp", "fn")))


def win_tie_loss(deltas):
    return dict(wins=sum(x > 0 for x in deltas), ties=sum(x == 0 for x in deltas),
                losses=sum(x < 0 for x in deltas))


def aggregate(rows):
    result = {}
    for arm in ARMS:
        scores = [r["arms"][arm] for r in rows]
        result[arm] = dict(configuration_means={k: statistics.mean(s[k] for s in scores)
                                                for k in REPORT_KEYS}, pooled=pooled(scores))
    for challenger, ref in (("robust", "graphcr"), ("single_model", "graphcr"),
                            ("robust", "single_model")):
        ds = [f_delta(r["arms"][challenger], r["arms"][ref]) for r in rows]
        result[f"{challenger}_vs_{ref}"] = dict(mean=statistics.mean(ds), median=statistics.median(ds),
            minimum=min(ds), maximum=max(ds), sample_sd=statistics.stdev(ds) if len(ds)>1 else None,
            **win_tie_loss(ds))
    return result


def main():
    manifest = read(RUN / "manifest.json")
    completed = read(RUN / "last_invocation.json")
    assert len(manifest) == 13 and len({j["dataset"] for j in manifest}) == 5
    assert completed["failed"] == [] and completed["requested"] == [j["id"] for j in manifest]
    assert {p.stem for p in (RUN / "raw").glob("*.json") if not p.name.endswith(".artifacts.json")} == set(completed["requested"])
    assert {p.name.removesuffix(".artifacts.json") for p in (RUN / "raw").glob("*.artifacts.json")} == set(completed["requested"])
    config = read(SOURCE / "configs/partition_refinement.json")
    e01 = {(r["dataset"], r["threshold"]): r for r in
           yaml.safe_load((ROOT / "configs/experiment_manifest.yaml").read_text(encoding="utf-8"))["experiments"]
           if r["group"] == "E01"}
    vendor = ROOT / "vendor/graphCR/graphCR"
    software = {name: version(name) for name in ("numpy", "networkx", "scikit-learn", "scipy")}
    software["python"] = platform.python_version()
    paper = read(OUT / "GRAPHCR_FIGURE7_DIGITIZATION.json")
    reference = {r["id"]: r for r in paper["bars"]}
    rows, gold_by_dataset = [], {}
    for job in manifest:
        jid = job["id"]
        print("Auditing", jid, flush=True)
        result = read(RUN / "raw" / (jid + ".json"))
        artifact = read(RUN / "raw" / (jid + ".artifacts.json"))
        assert result["status"] == "completed" and all(result[k] == v for k, v in job.items())
        assert stable_hash({k:v for k,v in job.items() if k!="config_hash"}) == artifact["config_hash"] == job["config_hash"]
        assert job["config"] == config and job["software"] == software and job["oracle_type"] == "perfect"
        assert job["noise_ratio"] == 0 and config["seed"] == 31
        for file, digest in job["code"].items():
            check = (stable_hash({p.relative_to(vendor).as_posix(): sha(p.read_bytes())
                                  for p in vendor.rglob("*.py")}) if file == "vendor"
                     else sha((SOURCE / file).read_bytes()))
            assert check == digest, (file, digest, check)
        folder = ROOT / job["input_graph"]
        combined = hashlib.sha256()
        per_file_hashes = {}
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            name = path.relative_to(folder).as_posix()
            data = path.read_bytes()
            combined.update(name.encode())
            combined.update(data)
            per_file_hashes[name] = sha(data)
        assert combined.hexdigest() == job["input_graph_checksum"]
        assert all(e01[job["dataset"],job["threshold"]][k] == job[k] for k in
                   ("input_graph", "input_graph_checksum", "initial_training_size", "iteration_budget",
                    "bootstrap_classifier_count"))
        records, sources, weights, edge_rows, outside, conflicting = dataset_files(folder, config["seed"])
        assert len(records) == result["records"]
        gold_hash = stable_hash(records)
        assert gold_by_dataset.setdefault(job["dataset"], gold_hash) == gold_hash
        gold = gold_pairs(records)
        explicit_gold = folder / "gold_standard.csv"
        reference_check = None
        if explicit_gold.exists():
            with explicit_gold.open(encoding="utf-8", newline="") as stream:
                explicit = {tuple(sorted(p[:2])) for p in csv.reader(stream) if len(p)>=2}
            reference_check = dict(pair_count=len(explicit), same_pairs=explicit == gold,
                                   only_file=len(explicit - gold), only_metadata=len(gold - explicit))
        graph_components = components(records, weights)
        observed, regions = filter_scope(records, sources, weights)
        bound = sum(regions[u]==regions[v] for u,v in gold)
        raw_bound = sum(graph_components[u]==graph_components[v] for u,v in gold)
        # A pure group must also be connected using observed *same-entity* edges.
        truth_connected = components(records, (p for p in observed if p in gold))
        pure_bound = sum(truth_connected[u]==truth_connected[v] for u,v in gold)
        ledger = {(min(u,v), max(u,v)): z for u,v,z in artifact["queried_labels"]}
        assert len(ledger) == len(artifact["queried_labels"]) == result["labels_used"] == config["labeling_budget"]
        assert all(u!=v and (u,v) in observed and z == int((u,v) in gold) for (u,v),z in ledger.items())
        assert result["refinement_oracle_queries"] == 0
        labels = result["learning"]
        assert labels["training_rows"] <= 2000 and not labels["seed_fallback"] and not labels["model_search_fallback"]
        owned = {arm: artifact["partitions"][arm] for arm in ARMS}
        pred, metrics, unqueried, shape, operations = {}, {}, {}, {}, {}
        for arm, groups in owned.items():
            included = [u for g in groups for u in g]
            assert all(groups) and len(included) == len(set(included)) == len(records) and set(included)==set(records)
            assert all(len({regions[u] for u in group}) == 1 for group in groups)
            pred[arm] = pairs(groups)
            metrics[arm] = measure(pred[arm], gold)
            unqueried[arm] = measure(pred[arm], gold, ledger.keys())
            assert all(math.isclose(metrics[arm][k], result["arms"][arm][k], abs_tol=1e-14, rel_tol=0)
                       for k in REPORT_KEYS)
            # Independent contingency cross-check on every partition.
            assert metrics[arm]["tp"] == sum(math.comb(n, 2) for group in groups
                  for n in Counter(records[u] for u in group).values())
            predicted_idx = {u: i for i, group in enumerate(groups) for u in group}
            fp_by_cluster = [
                (math.comb(len(group),2)-sum(math.comb(n,2) for n in Counter(records[u] for u in group).values()),
                 len(group), len({records[u] for u in group}), min(group))
                for group in groups]
            gold_by_entity = Counter(records.values())
            miss_by_entity = [(math.comb(n,2)-sum(math.comb(c,2) for c in cs.values()), n, len(cs), entity)
                              for entity,cs in _entity_groups(records, predicted_idx).items()
                              for n in [gold_by_entity[entity]]]
            shape[arm] = dict(clusters=len(groups), largest=max(map(len,groups)),
                largest_false_positive_clusters=sorted(fp_by_cluster, reverse=True)[:5],
                largest_false_negative_entities=sorted(miss_by_entity, reverse=True)[:5],
                fragmented_entities=sum(item[2]>1 for item in miss_by_entity),
                incorrect_ledger_answers_predicted=sum(((u,v) in pred[arm]) != bool(z) for (u,v),z in ledger.items()))
        # Map logged region's lexicographically first node to independently filtered region ID.
        for arm, log in artifact["decision_logs"].items():
            assert log["regions"] == len(set(regions.values())) and all(regions[e["region"]]==e["region"] for e in log["edits"])
            effects = score_replacements(owned, pred, gold, regions, "graphcr", arm, log["edits"])
            pair_effect = pair_diagnostics(pred["graphcr"], pred[arm], gold)
            assert all(sum(e[k] for e in effects)==v for k,v in pair_effect.items())
            assert all(e["log_count"] for e in effects)
            effect_map = {e["region"]: e for e in effects}
            logged_sizes = {e["region"]: e["bank_size"] for e in log["edits"]}
            passes = config["sweeps"] if any(e["sweep"] == 1 for e in log["edits"]) else 1
            candidate_eval_lower = passes * (log["disputed_regions"] - len(logged_sizes)
                                            + sum(max(1, n-1) for n in logged_sizes.values()))
            replay = None
            if len(effect_map) == len(logged_sizes) == len(log["edits"]):
                before = metrics["graphcr"]
                replay = Counter()
                for edit in log["edits"]:
                    e = effect_map[edit["region"]]
                    dt = e["added_tp"]-e["removed_tp"]
                    df = e["added_fp"]-e["removed_fp"]
                    after = counts_to_metrics(before["tp"]+dt, before["fp"]+df, before["fn"]-dt)
                    delta = after["f1"]-before["f1"]
                    e["observed_delta_at_step"] = delta
                    replay["gain" if delta>1e-14 else "loss" if delta< -1e-14 else "tie"] += 1
                    before = after
                assert before == metrics[arm]
            operations[arm] = dict(
                regions=log["regions"], disputed_regions=log["disputed_regions"],
                accepted=len(log["edits"]), accepted_per_sweep=dict(Counter(e["sweep"] for e in log["edits"])),
                accepted_cluster_count_direction=dict(Counter(
                    "increase" if e["clusters_after"]>e["clusters_before"] else
                    "decrease" if e["clusters_after"]<e["clusters_before"] else "unchanged"
                    for e in log["edits"])),
                candidate_score_calls_lower_bound=candidate_eval_lower,
                actual_f1_step_directions=dict(replay) if replay is not None else None,
                screened_regions_with_no_acceptance=log["disputed_regions"]-len({e["region"] for e in log["edits"]}),
                positive_net_regions=sum(e["standalone_delta"]>1e-14 for e in effects),
                negative_net_regions=sum(e["standalone_delta"]< -1e-14 for e in effects),
                zero_net_regions=sum(abs(e["standalone_delta"])<=1e-14 for e in effects),
                net_region_types=dict(Counter(e["type"] for e in effects)),
                effects=effects, pair_effect=pair_effect)
        ds, pub = job["dataset"], reference[jid]
        f0, f1 = metrics["graphcr"]["f1"], metrics["robust"]["f1"]
        assert all(math.isclose(metrics[a][k]-metrics["graphcr"][k],result["delta_vs_graphcr"][a][k],
                                rel_tol=0,abs_tol=1e-14)
                   for a in ARMS[1:] for k in ("tp","fp","fn","f1"))
        staged = RUN / "parallel_stage/raw" / (jid + ".json")
        if staged.exists():
            assert staged.read_bytes() == (RUN / "raw" / (jid + ".json")).read_bytes()
            assert staged.with_name(jid + ".artifacts.json").read_bytes() == (RUN / "raw" / (jid + ".artifacts.json")).read_bytes()
        worker_log = (RUN / ("parallel_stage/logs" if staged.exists() else "logs") / (jid + ".log")).read_text(encoding="utf-8")
        assert "Traceback (most recent call last)" not in worker_log and "Best Hyperparameters:" in worker_log
        logged_metrics = [json.loads(line) for line in worker_log.splitlines() if line.startswith('{"id":')]
        assert len(logged_metrics)==1 and logged_metrics[0]["id"]==jid and logged_metrics[0]["labels"]==2000
        assert all(math.isclose(logged_metrics[0]["f1"][a], metrics[a]["f1"], rel_tol=0, abs_tol=1e-14) for a in ARMS)
        seeds = [line.strip("\r") for line in worker_log.splitlines() if line.strip() == "(20,)"]
        assert len(seeds) % 2 == 0 and seeds
        seed_attempts = len(seeds) // 2
        seed_calls = seed_attempts * job["initial_training_size"]
        active_calls = labels["training_rows"] - job["initial_training_size"]
        total_calls = seed_calls + active_calls
        assert total_calls >= len(ledger)
        provenance = original_files(job["dataset"], folder, per_file_hashes)
        if job["dataset"] == "wdc":
            provenance.update(wdc_supervision(records, weights, ledger))
        differences = score_replacements(owned, pred, gold, regions, "single_model", "robust", ())
        single_touched = {e["region"] for e in artifact["decision_logs"]["single_model"]["edits"]}
        robust_touched = {e["region"] for e in artifact["decision_logs"]["robust"]["edits"]}
        for diff in differences:
            diff["single_touched"] = diff["region"] in single_touched
            diff["robust_touched"] = diff["region"] in robust_touched
        rows.append(dict(id=jid, dataset=ds, threshold=job["threshold"],
            input_graph=job["input_graph"], input_checksum=combined.hexdigest(), file_sha256=per_file_hashes,
            config_hash=job["config_hash"], gold_hash=gold_hash, explicit_gold_file=reference_check,
            provenance=provenance, records=len(records), gold_pairs=len(gold), edge_rows=edge_rows, unique_edges=len(weights),
            edge_rows_with_unknown_endpoint=outside, edge_weights_with_conflicting_duplicates=conflicting,
            filtered_edges=len(observed), regions=len(set(regions.values())),
            max_filtered_component=max(Counter(regions.values()).values()),
            raw_component_ceiling_tp=raw_bound, filtered_component_ceiling_tp=bound,
            connected_pure_ceiling_tp=pure_bound, filtered_recall_ceiling=bound/len(gold),
            raw_recall_ceiling=raw_bound/len(gold), connected_pure_recall_ceiling=pure_bound/len(gold),
            gold_missed_outside_filtered=len(gold)-bound, gold_missed_inside_filtered=bound-metrics["robust"]["tp"],
            published=pub, arms=metrics, unqueried_pair_metrics=unqueried,
            robust_minus_published=f1-pub["f1"], absolute_f1_gain=f1-f0,
            relative_f1_gain=(f1-f0)/f0, remaining_f1_deficit_reduction=(f1-f0)/(1-f0),
            oracle=dict(saved_unique=len(ledger), duplicate_ledger_rows=0, positive=sum(ledger.values()),
                        negative=len(ledger)-sum(ledger.values()), training_rows=labels["training_rows"],
                        warm_start_attempts=seed_attempts, inferred_seed_probes=seed_calls,
                        retained_warm_start_labels=job["initial_training_size"],
                        inferred_active_training_labels=active_calls, inferred_total_calls=total_calls,
                        inferred_cache_hits=total_calls-len(ledger), refinement_queries=0,
                        phase_inference="two graipher shape log lines per warm-start attempt and saved final training row count"),
            shape=shape, operations=operations, robust_vs_single_region_effects=differences,
            ledger_contradictions={arm:dict(Counter("missed_positive" if z else "included_negative"
                  for pair,z in ledger.items() if (pair in pred[arm])!=bool(z))) for arm in ARMS},
            robust_vs_single_pair_effect=pair_diagnostics(pred["single_model"],pred["robust"],gold),
            timing=dict(total=result["runtime_seconds"], incumbent=result["incumbent_seconds_including_input"],
                        **result["refinement_seconds"], parallel_stage=staged.exists())))
    datasets = {ds: aggregate([r for r in rows if r["dataset"]==ds]) for ds in sorted(gold_by_dataset)}
    summary = aggregate(rows)
    for arm in ARMS[1:]:
        summary[arm + "_operations"] = {key: sum(r["operations"][arm][key] for r in rows)
            for key in ("accepted","disputed_regions","screened_regions_with_no_acceptance",
                        "candidate_score_calls_lower_bound","positive_net_regions","negative_net_regions","zero_net_regions")}
        summary[arm + "_operations"]["net_region_types"] = dict(sum(
            (Counter(r["operations"][arm]["net_region_types"]) for r in rows), Counter()))
        summary[arm + "_operations"]["pair_effect"] = dict(sum(
            (Counter(r["operations"][arm]["pair_effect"]) for r in rows), Counter()))
        summary[arm + "_operations"]["actual_f1_step_directions"] = dict(sum(
            (Counter(r["operations"][arm]["actual_f1_step_directions"] or {}) for r in rows), Counter()))
    summary["robust_vs_single_region_effect_counts"] = [
        dict(single_touched=s, robust_touched=b, direction=direction, regions=sum(
            e["single_touched"]==s and e["robust_touched"]==b and
            ("higher" if e["standalone_delta"]>1e-14 else "lower" if e["standalone_delta"]< -1e-14
             else "equal")==direction for r in rows for e in r["robust_vs_single_region_effects"]))
        for s,b,direction in itertools.product((False,True),(False,True),("higher","lower","equal"))]
    summary["oracle_totals"] = {key:sum(r["oracle"][key] for r in rows)
        for key in ("saved_unique","inferred_seed_probes","inferred_active_training_labels",
                    "inferred_total_calls","inferred_cache_hits","refinement_queries")}
    summary["remaining_outside_filtered"] = sum(r["gold_missed_outside_filtered"] for r in rows)
    summary["robust_vs_published"] = dict(mean=statistics.mean(r["robust_minus_published"] for r in rows),
        above_digitization=sum(r["robust_minus_published"]>r["published"]["digitization_tolerance"] for r in rows),
        within_digitization=sum(abs(r["robust_minus_published"])<=r["published"]["digitization_tolerance"] for r in rows),
        below_digitization=sum(r["robust_minus_published"]< -r["published"]["digitization_tolerance"] for r in rows),
        **win_tie_loss([r["robust_minus_published"] for r in rows]))
    summary["timing_worker_seconds"] = {k:sum(r["timing"][k] for r in rows)
                                       for k in ("total","incumbent","single_model","robust")}
    summary["campaign_wall_seconds_file_estimate"] = (
        (RUN / "last_invocation.json").stat().st_mtime - (RUN / "manifest.json").stat().st_mtime)
    summary["development_unqueried_pair_mean_f1"] = {
        a: statistics.mean(r["unqueried_pair_metrics"][a]["f1"] for r in rows) for a in ARMS}
    payload = dict(status="seed_31_development_audit", completed=completed, config=config, code=manifest[0]["code"],
                   frozen_manifest_sha256=sha((RUN / "manifest.json").read_bytes()),
                   frozen_config_sha256=sha((SOURCE / "configs/partition_refinement.json").read_bytes()),
                   frozen_pdf_sha256=paper["pdf_sha256"],
                   software=software, summary=summary, datasets=datasets, rows=rows,
                   audit_limits=["No prediction probability, fitted estimator, candidate or per-invocation oracle trace",
                                "No recorded peak RAM or separate original GraphCR stage timings",
                                "Raw WDC pipeline is locally reconstructed", "No confirmation seeds executed"])
    dump(OUT / "COMPLETE_SCIENTIFIC_VALIDATION.json", payload)
    columns = []
    for r in rows:
        row = {k:r[k] for k in ("id","dataset","threshold","records","gold_pairs","config_hash","input_checksum",
                  "gold_hash","raw_recall_ceiling","filtered_recall_ceiling","connected_pure_recall_ceiling",
                  "gold_missed_outside_filtered","gold_missed_inside_filtered","robust_minus_published",
                  "absolute_f1_gain","relative_f1_gain","remaining_f1_deficit_reduction")}
        for key in ("f1","digitization_tolerance"):
            row[f"published_{key}"] = r["published"][key]
        for arm in ARMS:
            row.update({f"{arm}_{k}":v for k,v in r["arms"][arm].items()})
            row[f"{arm}_unqueried_f1"]=r["unqueried_pair_metrics"][arm]["f1"]
        for key in ("tp","fp","fn","precision","recall"):
            row[f"robust_delta_{key}"]=r["arms"]["robust"][key]-r["arms"]["graphcr"][key]
        for key in ("total","incumbent","single_model","robust"):
            row[f"{key}_seconds"]=r["timing"][key]
        for arm in ARMS[1:]:
            for key in ("accepted","disputed_regions","candidate_score_calls_lower_bound"):
                row[f"{arm}_{key}"]=r["operations"][arm][key]
        for key in ("saved_unique","positive","negative","training_rows","warm_start_attempts","inferred_seed_probes","inferred_active_training_labels","inferred_total_calls","inferred_cache_hits","refinement_queries"):
            row[f"oracle_{key}"]=r["oracle"][key]
        columns.append(row)
    with (OUT/"COMPLETE_SCIENTIFIC_VALIDATION.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=columns[0])
        writer.writeheader()
        writer.writerows(columns)
    print(json.dumps(summary,indent=2))


def original_files(dataset, folder, hashes):
    if dataset.startswith("dexter"):
        archive = BENCH / "raw" / "DEXTER" / (folder.parent.name + ".zip")
        prefix = folder.parent.name + "/" + folder.name + "/"
        with ZipFile(archive) as source:
            expected = {n[len(prefix):]: sha(source.read(n)) for n in source.namelist()
                        if n.startswith(prefix) and not n.endswith("/")}
        return dict(source=str(archive.relative_to(ROOT)), archived_all_files_equal=expected==hashes,
                    archive_only=sorted(expected.keys()-hashes.keys()),
                    local_only=sorted(hashes.keys()-expected.keys()),
                    different_bytes=sorted(k for k in expected.keys() & hashes.keys() if expected[k]!=hashes[k]))
    if dataset == "musicbrainz":
        upstream = ROOT / "vendor/graphCR/test_data/DS2-MusicBrainz" / folder.name
        expected = {p.name:sha(p.read_bytes()) for p in upstream.iterdir() if p.is_file()}
        return dict(source=upstream.relative_to(ROOT).as_posix(), repository_all_files_equal=expected==hashes,
                    different_bytes=sorted(k for k in expected.keys() | hashes.keys() if expected.get(k)!=hashes.get(k)))
    return dict(source="local WDC reconstruction", original_graph_byte_identity_verified=False)


def wdc_supervision(records, weights, ledger):
    task = BENCH / "raw/ALMSER/benchmark_tasks/lspc_computers"
    source_gold = {}
    for path in sorted((task / "sources").glob("*.csv")):
        with path.open(encoding="latin1", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                source_gold[f"{path.stem}_{row['id']}"] = row["cluster_id"]
    assert all(source_gold.get(u)==label for u,label in records.items())
    candidates = {}
    for path in sorted((task / "feature_vector_files").glob("*.csv")):
        left, right = path.stem.split("_", 1)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                candidates.setdefault(row["pair_id"], (f"{left}_{row['source_id']}",
                    f"{right}_{row['target_id']}", row["label"].lower()=="true"))
    incident_positive = {u for a,b,z in candidates.values() if z for u in (a,b)}
    assert set(records) == incident_positive
    filtered = [p for p in candidates.values() if p[0] in incident_positive and p[1] in incident_positive]
    trace = read(ROOT / "checkpoints/wdc_active_learning_trace.json")
    traced = [filtered[i] for batch in trace for i in batch["selected_indices"]]
    upstream_pairs = {tuple(sorted((a,b))) for a,b,_ in traced}
    assert len(filtered)==29746 and len(traced)==len(upstream_pairs)==1000
    assert sum(z for _,_,z in traced)==536
    assert all((a in records and b in records) for a,b,_ in traced)
    return dict(raw_source_rows=len(source_gold), records_gold_ids_match_raw=True,
        raw_true_pair_incident_records=len(incident_positive), all_selected_records_match=True,
        upstream_train_pairs=len(upstream_pairs), upstream_seen_in_graph=len(upstream_pairs & weights.keys()),
        upstream_train_pairs_also_in_graphcr_ledger=len(upstream_pairs & ledger.keys()),
        upstream_num_labels_disagree_with_entity_closure=sum(z!=(records[a]==records[b]) for a,b,z in traced),
        end_to_end_unique_training_pairs=len(upstream_pairs | ledger.keys()),
        upstream_selection_uses_ground_truth=True, upstream_calibration_folds=3,
        upstream_seed_uses_label_stratification=True)


def _entity_groups(records, predicted_idx):
    output = defaultdict(Counter)
    for u, entity in records.items():
        output[entity][predicted_idx[u]] += 1
    return output


if __name__ == "__main__":
    main()

