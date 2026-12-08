"""Replay controlled downstream V1 ablations using frozen regional checkpoints."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
from itertools import groupby
import json
from math import lgamma
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import psutil

from ablation_inputs import (HERE, independent_metrics, jobs, load_gold, load_inputs,
                             same_groups)
import partition_refinement as frozen
from run_confirmation import (atomic_directory, digest, save_gzip, save_index,
                              validate_index)
from run_experiments import hash_value, save

ARMS = ("A3", "A4", "A5", "A6")


@dataclass(frozen=True)
class Bank:
    partitions: tuple
    weights: np.ndarray
    draws: np.ndarray


def banks_from_archive(path, regions, num_models, num_draws):
    expected = {region.nodes[0]: len(region.nodes) for region in regions if len(region.nodes) > 1}
    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "bank":
                continue
            key = row["region"]
            partitions = tuple(map(tuple, row["partitions"]))
            weights = np.asarray(row["weights"])
            draws = np.asarray(row["truth_partition_indices"])
            if (key in result or key not in expected or not partitions
                    or any(len(p) != expected[key] for p in partitions)
                    or len(partitions) != len(set(partitions))
                    or weights.shape != (num_models, len(partitions))
                    or not np.isfinite(weights).all() or np.any(weights < 0)
                    or not np.allclose(weights.sum(axis=1), 1)
                    or draws.shape != (num_models, num_draws)
                    or not np.issubdtype(draws.dtype, np.integer)
                    or np.any(draws < 0) or np.any(draws >= len(partitions))):
                raise ValueError(f"Invalid frozen candidate bank for region {key}")
            result[key] = Bank(partitions, weights, draws)
    if result.keys() != expected.keys():
        raise ValueError("Archived bank coverage differs from frozen non-singleton regions")
    return result


def constrained_local_bank(region, model, limit):
    """Simple unperturbed one-block relocations from the constrained incumbent."""
    block_for, forbidden = frozen.constrained_blocks(region)
    start = frozen.constrained_start(region.incumbent, block_for, forbidden)
    sizes = Counter(block_for)
    groups, mass = defaultdict(set), Counter()
    for u, part in enumerate(start):
        groups[part].add(u)
        mass[part] += sizes[u]
    neighbors = [set() for _ in forbidden]
    for u, v, _ in region.edges + region.labels:
        a, b = block_for[u], block_for[v]
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
    links = [defaultdict(float) for _ in forbidden]
    for u, v, weight in frozen.signed_edges(region, model):
        a, b = block_for[u], block_for[v]
        if a != b:
            links[a][start[b]] += weight
            links[b][start[a]] += weight
    fresh = max(start) + 1

    def expand(labels):
        parts = frozen.connected_parts(labels, neighbors)
        return tuple(parts[b] for b in block_for)

    result = {expand(start)}
    if len(result) < limit:
        result.add(expand(tuple(range(len(forbidden)))))
    proposals = []
    for u, old in enumerate(start):
        size = sizes[u]
        removed = lgamma(mass[old] + 1) - lgamma(mass[old] - size + 1)
        for new in set(links[u]) | {fresh}:
            if new == old or not forbidden[u].isdisjoint(groups.get(new, ())):
                continue
            added = lgamma(mass[new] + size + 1) - lgamma(mass[new] + 1)
            signed_gain = links[u][new] - links[u][old] - model.size_penalty * (added - removed)
            proposals.append((-signed_gain, u, new))
    # Keep generation itself bounded by the candidate count; normalization may merge duplicates.
    for _, u, new in sorted(proposals)[:limit]:
        if len(result) == limit:
            break
        result.add(expand(start[:u] + (new,) + start[u + 1:]))
    return tuple(sorted(result))


def screening(region, bank, models):
    parts = bank.partitions
    index = parts.index(region.incumbent) if region.incumbent in parts else None
    eligible = len(parts) > 1 or index is None
    ambiguous = index is None or bool(np.any(bank.weights[:, index] < 0.80))
    return eligible, eligible and (ambiguous or frozen.is_disputed(region, models))


def random_screen(eligible, selected, seed):
    """Match the frozen count within exact bank-size and coarse record-size strata."""
    def stratum(item):
        region, bank = item
        return len(region.nodes).bit_length(), len(bank.partitions), region.incumbent in bank.partitions

    target = Counter(stratum(item) for item in selected)
    out = []
    for key, group in groupby(sorted(eligible, key=stratum), key=stratum):
        def priority(item):
            raw = json.dumps([seed, item[0].nodes], separators=(",", ":"))
            return hashlib.sha256(raw.encode()).digest(), item[0].nodes

        out.extend(sorted(group, key=priority)[:target[key]])
    if len(out) != len(selected):
        raise RuntimeError("Matched screen retained a different number of regions")
    return out


def replay(data, banks, arm):
    """Select with simulated truths only. No access to evaluation labels."""
    if arm not in ("A1", "A2", *ARMS):
        raise ValueError(f"Unknown ablation arm {arm}")
    cfg = data.job["config"]
    models = tuple(frozen.EvidenceModel(**m) for m in cfg["models"])
    truth_pairs = np.zeros((len(models), cfg["draws"]), dtype=np.int64)
    current_tp = np.zeros_like(truth_pairs)
    predicted = sum(frozen.pair_count(region.incumbent) for region in data.regions)
    pair_universe = sum(len(r.nodes) * (len(r.nodes) - 1) // 2 for r in data.regions)
    eligible, selected = [], []
    for region in data.regions:
        if len(region.nodes) == 1:
            continue
        bank = banks[region.nodes[0]]
        truth_pairs += np.asarray([frozen.pair_count(part) for part in bank.partitions])[bank.draws]
        current_tp += np.asarray([frozen.intersection_count(region.incumbent, truth)
                                  for truth in bank.partitions])[bank.draws]
        possible, disputed = screening(region, bank, models)
        if possible:
            eligible.append((region, bank))
        if disputed:
            selected.append((region, bank))
    reference = {r.nodes[0] for r, _ in selected}
    if arm == "A6":
        selected = random_screen(eligible, selected, cfg["seed"])

    chosen = {r.nodes: r.incumbent for r in data.regions}
    actions = []
    for region, bank in sorted(selected, key=lambda item: (-len(item[0].nodes), item[0].nodes)):
        candidates = bank.partitions
        _, forbid = frozen.constrained_blocks(region)
        if arm == "A4" and len(forbid) > cfg["exact_limit"]:
            candidates = constrained_local_bank(region, models[len(models) // 2], len(candidates))
        actions.append((region, bank, candidates))

    events = []
    evaluated = visited = 0
    for sweep in range(cfg["sweeps"]):
        edits = 0
        for region, bank, candidates in actions:
            current = chosen[region.nodes]
            current_pairs = frozen.pair_count(current)
            current_tp_by_truth = np.asarray([frozen.intersection_count(current, truth)
                                              for truth in bank.partitions])
            best, best_key = None, None
            visited += 1
            for candidate in set(candidates + (region.incumbent,)) - {current}:
                delta_pred = frozen.pair_count(candidate) - current_pairs
                delta_tp = (np.asarray([frozen.intersection_count(candidate, truth)
                                       for truth in bank.partitions]) - current_tp_by_truth)[bank.draws]
                if arm == "A3":
                    # Gain in expected corrected within-region pair classifications.
                    gain = (2 * delta_tp - delta_pred).mean(axis=1) / max(1, pair_universe)
                else:
                    gain = frozen.paired_gain(predicted, current_tp, truth_pairs,
                                              delta_pred, delta_tp).mean(axis=1)
                score = float(gain[len(models) // 2] if arm == "A2" else gain.min())
                evaluated += 1
                key = (-score, candidate)
                if best_key is None or key < best_key:
                    best = candidate, delta_pred, delta_tp, gain
                    best_key = key
            if best is None:
                continue
            # A5 changes only the acceptance gate; ranking remains worst-model expected F1.
            gate = float(best[3].mean()) if arm == "A5" else -best_key[0]
            if gate <= cfg["minimum_gain"]:
                continue
            candidate, delta_pred, delta_tp, gain = best
            chosen[region.nodes] = candidate
            current_tp += delta_tp
            predicted += delta_pred
            edits += 1
            events.append({"sweep": sweep + 1, "region": region.nodes[0], "before": current,
                           "after": candidate, "model_gains": gain.tolist(), "acceptance_gain": gate})
        if not edits:
            break

    groups = []
    for region in data.regions:
        local = defaultdict(list)
        for node, cluster in zip(region.nodes, chosen[region.nodes]):
            local[cluster].append(node)
        groups.extend(local.values())
    processed = {r.nodes[0] for r, _ in selected}
    info = {"eligible_regions": len(eligible), "processed_regions": len(processed),
            "screen_changes": len(processed.symmetric_difference(reference)),
            "region_visits": visited, "candidate_slot_budget": sum(len(b.partitions) + 1 for _, b in selected),
            "candidate_slots": sum(len(c) + 1 for _, _, c in actions), "candidate_evaluations": evaluated,
            "accepted_edits": len(events), "region_visits_without_edit": visited - len(events),
            "candidate_evaluations_not_accepted": evaluated - len(events)}
    return groups, events, info


def audit_events(data, events, gold):
    """Independently audit each accepted operation in its actual global context."""
    by_region = {r.nodes[0]: r for r in data.regions}
    current = independent_metrics(data.partitions["graphcr"], gold)
    total_tp = current["tp"]
    true_pairs = current["tp"] + current["fn"]
    predicted = current["tp"] + current["fp"]
    states = {r.nodes[0]: r.incumbent for r in data.regions}
    summary = {"beneficial_edits": 0, "harmful_edits": 0, "neutral_edits": 0, "incumbent_returns": 0,
               "largest_changed_region": 0}

    def stats(labels, nodes):
        use, truth = Counter(labels), Counter(zip(labels, (gold[u] for u in nodes)))
        return tuple(sum(n * (n - 1) // 2 for n in counts.values()) for counts in (use, truth))

    for event in events:
        region = by_region[event["region"]]
        if states[event["region"]] != event["before"]:
            raise ValueError("Recorded edits do not form a continuous replay")
        states[event["region"]] = event["after"]
        after = event["after"]
        if after != region.incumbent and any((after[u] == after[v]) != bool(label)
                                             for u, v, label in region.labels):
            raise ValueError("Non-incumbent replacement violates frozen oracle constraints")
        before_pairs, before_tp = stats(event["before"], region.nodes)
        after_pairs, after_tp = stats(after, region.nodes)
        delta_pairs, delta_tp = after_pairs - before_pairs, after_tp - before_tp
        # Compare exact integer cross-products so metric ties do not depend on rounding.
        sign = delta_tp * (predicted + true_pairs) - total_tp * delta_pairs
        category = "beneficial" if sign > 0 else "harmful" if sign < 0 else "neutral"
        summary[category + "_edits"] += 1
        summary["incumbent_returns"] += int(after == region.incumbent)
        summary["largest_changed_region"] = max(summary["largest_changed_region"], len(region.nodes))
        event.update(delta_true_positives=delta_tp, delta_false_positives=delta_pairs - delta_tp,
                     exact_effect=category)
        total_tp += delta_tp
        predicted += delta_pairs
    summary["audited_final_tp"] = total_tp
    summary["audited_final_predicted_pairs"] = predicted
    return summary


def peak_rss():
    mem = psutil.Process().memory_info()
    if sys.platform == "win32":
        return mem.peak_wset
    import resource
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def run(graph_id, output, selected):
    data = load_inputs(graph_id)
    cfg = data.job["config"]
    path = output / graph_id
    sources = {name: digest(HERE / name) for name in ("ablation.py", "ablation_inputs.py")}
    key = hash_value({"source": sources, "config": data.job["config_hash"], "input": data.provenance})
    if path.exists():
        validate_index(path, key)
        report = json.loads((path / "result.json").read_text(encoding="utf-8"))
        if set(report["variants"]) != set(selected):
            raise ValueError("Completed artifact has a different requested arm set")
        return report
    banks = banks_from_archive(data.bank_path, data.regions, len(cfg["models"]), cfg["draws"])
    # Frozen checkpoints and instrumentation are checked by replaying both unchanged decisions.
    controls = {}
    for arm, original in (("A1", "robust"), ("A2", "single_model")):
        started, cpu_clock = perf_counter(), process_time()
        partition, events, info = replay(data, banks, arm)
        if not same_groups(partition, data.partitions[original]):
            raise ValueError(f"Frozen {original} replay differs from original membership")
        controls[arm] = (partition, events, {**info, "seconds": perf_counter() - started,
                                             "cpu_seconds": process_time() - cpu_clock})
    variants = {}
    for arm in selected:
        started, cpu_clock = perf_counter(), process_time()
        partition, events, info = replay(data, banks, arm)
        variants[arm] = (partition, events, {**info, "seconds": perf_counter() - started,
                                            "cpu_seconds": process_time() - cpu_clock})
    # Disclosure boundary: ground truth is opened only after all decisions finish.
    gold = load_gold(data.job)
    for arm, partition in data.partitions.items():
        score = independent_metrics(partition, gold)
        if not all(abs(score[k] - data.baseline[arm][k]) < 1e-12 for k in score):
            raise ValueError(f"Independent score differs from frozen {arm}")
    output.mkdir(parents=True, exist_ok=True)
    report = {"id": graph_id, "dataset": data.job["dataset"], "threshold": data.job["threshold"],
              "seed": cfg["seed"], "config_hash": data.job["config_hash"], "input": data.provenance,
              "implementation": sources, "frozen": data.baseline, "oracle_labels": data.oracle_labels,
              "additional_oracle_queries": 0, "records": len(gold), "controls": {}, "variants": {}}
    with atomic_directory(path) as temporary:
        for arm, (partition, events, info) in {**controls, **variants}.items():
            score = independent_metrics(partition, gold)
            audit = audit_events(data, events, gold)
            if (score["tp"] != audit["audited_final_tp"]
                    or score["tp"] + score["fp"] != audit["audited_final_predicted_pairs"]):
                raise ValueError("Independent final metrics disagree with audited accepted operations")
            group = "controls" if arm in controls else "variants"
            report[group][arm] = {"metrics": score, "search": info, "operation_audit": audit,
                                  "f1_gain_over_graphcr": score["f1"] - data.baseline["graphcr"]["f1"],
                                  "f1_gain_over_frozen_v1": score["f1"] - data.baseline["robust"]["f1"]}
            if arm in selected:
                save_gzip(temporary / f"{arm}.partition.json.gz", partition)
            save_gzip(temporary / f"{arm}.events.json.gz", events)
        report["peak_worker_rss_bytes"] = peak_rss()
        save(temporary / "result.json", report)
        save_index(temporary, key)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "run"])
    parser.add_argument("graph_id", nargs="?")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "ablation")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if args.action == "list":
        print(json.dumps({"eligible": [k for k, j in jobs().items() if j["config"]["seed"] != 31],
                          "missing_seed31": [k for k, j in jobs().items() if j["config"]["seed"] == 31]},
                         indent=2))
        return
    if args.graph_id not in jobs():
        parser.error("run requires a registered graph_id")
    if len(args.arms) != len(set(args.arms)):
        parser.error("ablation arms must be unique")
    print(json.dumps(run(args.graph_id, args.out, args.arms), indent=2))


if __name__ == "__main__":
    main()
