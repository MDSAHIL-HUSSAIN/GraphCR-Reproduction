"""Execute prespecified, paired frozen-V1 sensitivity replays."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
PROTOCOL_FILE = HERE / "sensitivity_protocol.json"
CONFIG_FILE = RESEARCH / "configs" / "partition_refinement.json"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

OPTION_KEYS = ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain", "models")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol():
    plan = read(PROTOCOL_FILE)
    if sha(CONFIG_FILE) != plan["reference_config_sha256"]:
        raise ValueError("Frozen V1 configuration SHA-256 differs from the protocol")
    return plan


def variants(plan):
    return {
        f"{family['id']}_{label}": (family, level)
        for family in plan["families"]
        for label, level in zip(("low", "high"), family["levels"])
    }


def options(variant):
    from partition_refinement import EvidenceModel

    frozen = read(CONFIG_FILE)
    opts = {key: frozen[key] for key in OPTION_KEYS}
    family, level = variants(protocol())[variant]
    field, op = family["target"], family["operator"]
    if op == "replace":
        opts[field] = level
    else:
        for model in opts["models"]:
            model[field] = model[field] + level if op == "add_to_model" else model[field] * level
    opts["models"] = tuple(EvidenceModel(**model) for model in opts["models"])
    return opts


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def balanced_seed(job):
    return job["config"]["seed"]


def trials(plan, frozen_jobs, families=None):
    seed31 = plan["development_seed"]
    diagnostics = set(plan["paired_diagnostics_seeds"])
    selected = set(families) if families is not None else None
    for graph_id, frozen in sorted(frozen_jobs.items()):
        seed = balanced_seed(frozen)
        if seed != seed31 and (selected is None or seed not in diagnostics):
            continue
        for variant, (family, _) in variants(plan).items():
            if seed == seed31 or family["id"] in selected:
                yield {"job": graph_id, "variant": variant, "seed": seed}


def process_peak_bytes():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * 1024 if sys.platform.startswith("linux") else peak


def run(graph_id, variant, out, input_cache):
    from .ablation_inputs import independent_metrics, load_gold, load_inputs, same_groups
    from confirmation_capture import RefinementCapture
    import partition_refinement as refinement

    plan = protocol()
    family, level = variants(plan)[variant]
    dest = out / "trials" / graph_id / variant
    data = load_inputs(graph_id, input_cache)
    frozen_seed = balanced_seed(data.job)
    if frozen_seed == plan["development_seed"] and data.provenance["kind"] != "exact_frozen_development_checkpoint":
        raise ValueError("Development sensitivity requires independently verified exact frozen inputs")
    identity = {
        "graph_id": graph_id,
        "variant": variant,
        "protocol_sha256": sha(PROTOCOL_FILE),
        "runner_sha256": sha(Path(__file__).resolve()),
        "frozen_config_sha256": sha(CONFIG_FILE),
        "frozen_refinement_sha256": sha(Path(refinement.__file__)),
        "frozen_job_config_hash": data.job["config_hash"],
        "input_provenance": data.provenance,
    }
    if dest.exists():
        metric = read(dest / "result.json")
        if metric["identity"] != identity or sha(dest / "partition.json.gz") != metric["partition_sha256"]:
            raise ValueError(f"Existing sensitivity result has different identity: {dest}")
        return metric

    # The observer is the same instrumentation already validated in the frozen
    # repeat campaign. This callback only records aggregate sizes and decisions.
    bank_sizes = Counter()
    records_per_bank = Counter()
    region_sizes = {region.nodes[0]: len(region.nodes) for region in data.regions}
    decision_trace = []
    evaluated_by_region = Counter()

    def count_event(event):
        if event["kind"] == "bank":
            size = len(event["partitions"])
            bank_sizes[size] += 1
            records_per_bank[region_sizes[event["region"]]] += 1
        else:
            current, replacement = event["current"], event["accepted"]
            evaluated_by_region[event["region"]] += len(event["scores"])
            if replacement is not None:
                decision_trace.append((event["region"], event["sweep"], current, replacement))

    observer = RefinementCapture(count_event)
    started_cpu, started_wall = process_time(), perf_counter()
    with observer.install():
        partition, decisions = refinement.refine(
            data.regions, frozen_seed, criterion="robust", **options(variant)
        )
    elapsed_wall, elapsed_cpu = perf_counter() - started_wall, process_time() - started_cpu
    peak = process_peak_bytes()

    # Unrestricted ground truth is first loaded after the frozen decision
    # procedure completes. Independently evaluate the materialized partition.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{variant}-", dir=dest.parent) as scratch:
        staging = Path(scratch)
        partition_file = staging / "partition.json.gz"
        with gzip.open(partition_file, "wt", encoding="utf-8") as handle:
            json.dump(partition, handle, separators=(",", ":"))
        with gzip.open(partition_file, "rt", encoding="utf-8") as handle:
            materialized = json.load(handle)
        audit_started = perf_counter()
        gold = load_gold(data.job)
        score = independent_metrics(materialized, gold)
        original = independent_metrics(data.partitions["graphcr"], gold)
        baseline = independent_metrics(data.partitions["robust"], gold)
        for name, verified in (("graphcr", original), ("robust", baseline)):
            if any(verified[key] != data.baseline[name][key] for key in ("tp", "fp", "fn")):
                raise ValueError(f"Archived {name} pair counts disagree with independent audit")
        audits = audit_operations(data.regions, decision_trace, materialized, gold, original, same_groups)
        if score["tp"] != audits["final_tp"] or score["tp"] + score["fp"] != audits["final_predicted"]:
            raise ValueError("Decision trace totals differ from independently rescored partition")
        result = {
            "identity": identity, "graph_id": graph_id, "dataset": data.job["dataset"],
            "threshold": data.job["threshold"], "seed": frozen_seed,
            "variant": variant, "family": family["id"], "level": level, "verified": True,
            "partition_sha256": sha(partition_file), "metrics": score,
            "frozen_robust": baseline, "original_graphcr": original,
            "delta_vs_frozen_robust_pp": 100 * (score["f1"] - baseline["f1"]),
            "delta_vs_graphcr_pp": 100 * (score["f1"] - original["f1"]),
            "unique_oracle_labels": data.oracle_labels, "refinement_oracle_queries": 0,
            "refinement_wall_seconds_with_observer": elapsed_wall,
            "refinement_cpu_seconds_with_observer": elapsed_cpu,
            "process_peak_rss_bytes_before_audit": peak,
            "operation_audit_seconds": perf_counter() - audit_started,
            "capture_counts": dict(observer.counts),
            "bank_sizes": dict(bank_sizes), "bank_region_sizes": dict(records_per_bank),
            "max_candidate_evaluations_per_region": max(evaluated_by_region.values(), default=0),
            "regions": decisions["regions"], "disputed_regions": decisions["disputed_regions"],
            "operation_audit": audits,
        }
        save(staging / "result.json", result)
        staging.rename(dest)
    return result



def audit_operations(regions, trace, final, gold, original, same_groups):
    by_name = {region.nodes[0]: region for region in regions}
    before = {region.nodes[0]: region.incumbent for region in regions}
    predicted = original["tp"] + original["fp"]
    positives = original["tp"] + original["fn"]
    tp = original["tp"]
    outcomes = Counter()
    for head, _, old, new in trace:
        region = by_name[head]
        if before[head] != old:
            raise ValueError("Recorded refinement decisions do not connect")
        before[head] = new
        def counts(labels):
            same = Counter(labels)
            correct = Counter(zip(labels, (gold[node] for node in region.nodes)))
            pair = lambda freq: sum(n * (n - 1) // 2 for n in freq.values())
            return pair(same), pair(correct)

        old_p, old_tp = counts(old)
        new_p, new_tp = counts(new)
        next_p = predicted + new_p - old_p
        next_tp = tp + new_tp - old_tp
        delta = next_tp * (predicted + positives or 1) - tp * (next_p + positives or 1)
        outcomes["beneficial" if delta > 0 else ("harmful" if delta < 0 else "neutral")] += 1
        predicted, tp = next_p, next_tp

    generated = []
    inherited_violations = introduced_violations = 0
    for head, labels in before.items():
        region = by_name[head]
        groups = defaultdict(list)
        for node, label in zip(region.nodes, labels):
            groups[label].append(node)
        generated.extend(groups.values())
        for i, j, answer in region.labels:
            if (labels[i] == labels[j]) != bool(answer):
                if (region.incumbent[i] == region.incumbent[j]) != bool(answer):
                    inherited_violations += 1
                else:
                    introduced_violations += 1
    if not same_groups(generated, final):
        raise ValueError("Recorded refinement trace disagrees with final regional partition")
    return {
        "beneficial": outcomes["beneficial"], "neutral": outcomes["neutral"], "harmful": outcomes["harmful"],
        "final_tp": tp, "final_predicted": predicted,
        "inherited_oracle_disagreements": inherited_violations,
        "introduced_oracle_disagreements": introduced_violations,
    }

def available(out):
    current = sha(PROTOCOL_FILE)
    rows = []
    for file in sorted((out / "trials").glob("*/*/result.json")):
        row = read(file)
        if (row["verified"] and row["identity"]["protocol_sha256"] == current
                and sha(file.parent / "partition.json.gz") == row["partition_sha256"]):
            rows.append(row)
    return rows


def choose(plan, expected, rows, permit_fallback):
    prespecified_count = plan["family_selection"]["count"]
    observed = {(r["graph_id"], r["variant"]): r for r in rows if r["seed"] == plan["development_seed"]}
    expected_id = {(r["job"], r["variant"]) for r in expected if r["seed"] == plan["development_seed"]}
    if observed.keys() != expected_id:
        if not permit_fallback:
            raise ValueError(f"Expected all {len(expected_id)} exact development diagnostics, have {len(observed)}")
        return {
            "mode": "fallback_preregistered_stress_tests",
            "families": plan["family_selection"]["fallback_if_exact_development_unavailable"],
            "verified_development_trials": len(observed),
        }
    levels = variants(plan)
    parameter_impacts = {}
    for variant, (family, _) in levels.items():
        values = [abs(row["delta_vs_frozen_robust_pp"]) for row in observed.values() if row["variant"] == variant]
        parameter_impacts[family["id"]] = max(parameter_impacts.get(family["id"], 0), mean(values))
    order = sorted(parameter_impacts, key=lambda family: (-parameter_impacts[family], family))
    return {
        "mode": "ranked_development_absolute_drift", "families": order[:prespecified_count],
        "verified_development_trials": len(observed), "parameter_impact_mean_absolute_pp": parameter_impacts,
    }


def signed_outcome(row):
    new, old = row["metrics"], row["frozen_robust"]
    denominator = lambda counts: 2 * counts["tp"] + counts["fp"] + counts["fn"] or 1
    diff = new["tp"] * denominator(old) - old["tp"] * denominator(new)
    return "wins" if diff > 0 else ("ties" if diff == 0 else "losses")


def summarize(out):
    rows = available(out)
    columns = [
        "graph_id", "dataset", "threshold", "seed", "variant", "family", "level",
        "tp", "fp", "fn", "precision", "recall", "f1", "delta_vs_frozen_robust_pp",
        "delta_vs_graphcr_pp", "refinement_wall_seconds_with_observer",
        "refinement_cpu_seconds_with_observer", "process_peak_rss_bytes_before_audit",
        "regions", "disputed_regions", "unique_oracle_labels", "refinement_oracle_queries",
    ]
    with (out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = row | row["metrics"]
            writer.writerow({key: flat[key] for key in columns})
    groups = {}
    for split, seeds in (("development", [31]), ("repeated", [41, 59, 71])):
        for variant in variants(protocol()):
            matched = [row for row in rows if row["variant"] == variant and row["seed"] in seeds]
            if matched:
                deltas = [row["delta_vs_frozen_robust_pp"] for row in matched]
                groups[f"{split}/{variant}"] = {
                    "completed": len(matched), "mean_delta_pp": mean(deltas), "min_delta_pp": min(deltas),
                    "max_delta_pp": max(deltas), **dict(Counter(map(signed_outcome, matched))),
                }
    save(out / "sensitivity.json", {"groups": groups, "verified_trials": len(rows)})
    lines = [
        "# V1 hyperparameter sensitivity", "",
        f"Verified {len(rows)} observed rows. Seed 31 and the previously exposed repeated seeds are summarized separately.",
        "", "| Split and setting | Verified rows | Mean Î” F1 (pp) | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {key} | {row['completed']} | {row['mean_delta_pp']:+.4f} | "
        f"{row['min_delta_pp']:+.4f} | {row['max_delta_pp']:+.4f} |"
        for key, row in groups.items()
    ]
    lines.extend(("", "Configuration means are descriptive. Thresholds share records and seeds reuse the same benchmarks.",
                  "The frozen V1 release retains the original settings.", ""))
    (out / "sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--plan", action="store_true")
    operation.add_argument("--select", action="store_true")
    operation.add_argument("--summarize", action="store_true")
    operation.add_argument("--job")
    parser.add_argument("--variant")
    parser.add_argument("--allow-incomplete-development", action="store_true")
    parser.add_argument("--input-cache", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results_sensitivity")
    args = parser.parse_args()
    if args.job:
        if args.variant is None:
            parser.error("--job requires --variant")
        result = run(args.job, args.variant, args.out, args.input_cache)
        print(json.dumps({"job": args.job, "variant": args.variant, "f1": result["metrics"]["f1"]}))
    elif args.summarize:
        args.out.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"verified_trials": summarize(args.out)}))
    else:
        from .ablation_inputs import jobs

        plan, frozen_jobs = protocol(), jobs()
        if args.select:
            expected = list(trials(plan, frozen_jobs))
            selection = choose(plan, expected, available(args.out), args.allow_incomplete_development)
            save(args.out / "selected_families.json", selection)
        else:
            selection_file = args.out / "selected_families.json"
            selection = read(selection_file) if selection_file.exists() else None
        print(json.dumps({
            "selection": selection,
            "trials": list(trials(plan, frozen_jobs, selection["families"] if selection else None)),
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
