"""Post-hoc truth access. Neither extraction nor inference imports this module."""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb

from inputs import gold_labels, ordered, owners


def measure(partition, truth):
    pred = sum(comb(len(group), 2) for group in partition)
    total = sum(comb(n, 2) for n in Counter(truth.values()).values())
    tp = sum(comb(n, 2) for group in partition
             for n in Counter(truth[u] for u in group).values())
    return dict(tp=tp, fp=pred-tp, fn=total-tp, precision=tp/pred if pred else 0.0,
                recall=tp/total if total else 0.0, f1=2*tp/(pred+total) if pred+total else 0.0)


def hit_count(left, right):
    return sum(n * right.get(label, 0) for label, n in left.items())


def diagnostics(data, truth, candidates, bank, vetoes, config):
    index, atom, raw, filtered = (data[k] for k in ("index", "atom", "raw", "filtered"))
    records = [truth[u] for u in data["ids"]]
    if set(truth) != set(index):
        raise ValueError("Different evaluation population")
    gold_by_atom = [Counter(truth[u] for u in g) for g in data["groups"]]
    scope_counts = Counter()
    retrieved = Counter()
    component_entities = defaultdict(list)
    for u, label in enumerate(records):
        component_entities[label].append(u)
    for ids in component_entities.values():
        for u, v in combinations(ids, 2):
            if filtered[u] == filtered[v]:
                scope_counts["inside_filtered"] += atom[u] != atom[v]
            else:
                scope = "discarded_scope" if raw[u] == raw[v] else "disconnected_raw"
                scope_counts[scope] += 1
                retrieved[scope] += (u, v) in candidates
    eligible_tp, eligible_pred, verified_tp, below_tau_true = 0, 0, 0, 0
    for (a, b), link in bank.items():
        matches = hit_count(gold_by_atom[a], gold_by_atom[b])
        verified_tp += matches
        if (a, b) not in vetoes and link.floor > config["tau"] and link.verified <= config["max_group_added_pairs"]:
            eligible_tp += matches
            eligible_pred += link.verified
        else:
            below_tau_true += matches
    baseline = {name: measure(data[key], truth)
                for name, key in (("graphcr", "baseline"), ("v1", "groups"))}
    for name, old_name in (("graphcr", "graphcr"), ("v1", "robust")):
        for key in ("tp", "fp", "fn"):
            if baseline[name][key] != data["saved"][old_name][key]:
                raise ValueError(f"Independent {name} metric differs: {key}")
    v1 = baseline["v1"]
    denom = 2*v1["tp"]+v1["fp"]+v1["fn"]
    outside = scope_counts["discarded_scope"]+scope_counts["disconnected_raw"]
    return dict(baseline=baseline, missed_by_scope=dict(scope_counts), retrieved_by_scope=dict(retrieved),
                outside=outside, retrieved_tp=sum(retrieved.values()),
                verified_fragment_tp=verified_tp, eligible_fragment_tp=eligible_tp,
                eligible_implied_pairs=eligible_pred, true_pairs_excluded_at_gate=below_tau_true,
                eligible_pool_pair_precision=eligible_tp/eligible_pred if eligible_pred else 0.0,
                retrieval_recall=sum(retrieved.values())/outside if outside else 0.0,
                empirical_precision_validates_target_distribution=False,
                cross_scope_f1_ceiling=2*(v1["tp"]+outside)/(denom+outside),
                verified_gate_f1_ceiling=2*(v1["tp"]+eligible_tp)/(denom+eligible_tp))


def audit_arm(data, final, history, truth, diagnostics, bank):
    groups = data["groups"]
    owners(final, data["index"])
    metrics = measure(final, truth)
    baseline = diagnostics["baseline"]["v1"]
    tp, fp = metrics["tp"]-baseline["tp"], metrics["fp"]-baseline["fp"]
    predicted = baseline["tp"]+baseline["fp"]
    total = baseline["tp"]+baseline["fn"]
    current_tp = baseline["tp"]
    entities = {i: Counter(truth[u] for u in group) for i, group in enumerate(groups)}
    sizes = {i: len(group) for i, group in enumerate(groups)}
    atoms = {i: (i,) for i in range(len(groups))}
    recovered = Counter()
    harm = 0
    for merge in history:
        a, b, new = (merge[k] for k in ("left", "right", "new"))
        left, right = entities.pop(a), entities.pop(b)
        correct = hit_count(left, right)
        exposure = merge["pairs"]
        merge["true_pairs"], merge["false_pairs"] = correct, exposure-correct
        merge["true_f1_change"] = (2*correct-2*current_tp/(predicted+total)*exposure)/(predicted+total+exposure)
        harm += merge["true_f1_change"] < 0
        current_tp += correct
        predicted += exposure
        sizes[new] = sizes.pop(a)+sizes.pop(b)
        entities[new] = left+right
        a_atoms, b_atoms = atoms.pop(a), atoms.pop(b)
        for x, y in product(a_atoms, b_atoms):
            if ordered(x, y) in bank:
                g, h = (Counter(truth[u] for u in groups[z]) for z in (x, y))
                recovered["direct_verified"] += hit_count(g, h)
        atoms[new] = a_atoms+b_atoms
    if tp != sum(m["true_pairs"] for m in history) or fp != sum(m["false_pairs"] for m in history):
        raise ValueError("Merge history disagrees with independently scored final partition")
    return dict(**metrics, gain_pp=100*(metrics["f1"]-baseline["f1"]),
                added_tp=tp, added_fp=fp, added_pair_precision=tp/(tp+fp) if tp+fp else None,
                recovered_verified_tp=recovered["direct_verified"],
                harmful_merges=harm, accepted=len(history),
                largest_recovered_cluster=max((sizes[i] for i in sizes if i >= len(groups)), default=0),
                largest_pair_exposure=max((m["pairs"] for m in history), default=0))


def gold_for(job):
    from inputs import ROOT
    return gold_labels(ROOT / job["input_graph"])

