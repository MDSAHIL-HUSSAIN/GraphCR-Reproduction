"""Summarize audited three-arm results, separating development from repeated seeds."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

from run import HERE, REFS, load, run, save


def score(row):
    tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
    return Fraction(2*tp, 2*tp+fp+fn) if tp+fp+fn else Fraction(0)


def compare(rows, control, treatment):
    deltas = [score(row["metrics"][treatment])-score(row["metrics"][control]) for row in rows]
    return dict(count=len(rows), mean_control_f1=mean(row["metrics"][control]["f1"] for row in rows),
                mean_treatment_f1=mean(row["metrics"][treatment]["f1"] for row in rows),
                mean_gain_pp=float(mean(deltas)*100), worst_gain_pp=float(min(deltas)*100),
                wins=sum(d > 0 for d in deltas), ties=deltas.count(0), losses=sum(d < 0 for d in deltas))


def summarize(rows):
    if not rows:
        return {}

    def comparisons(subset):
        return dict(cost_of_reallocation=compare(subset, "rf_v1_2000", "rf_v1_1800"),
                    verification_effect=compare(subset, "rf_v1_1800", "rf_v1_1800_verified"),
                    fixed_budget_effect=compare(subset, "rf_v1_2000", "rf_v1_1800_verified"))

    by_dataset, by_seed, by_graph = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
        by_seed[row["seed"]].append(row)
        by_graph[row["id"].rsplit("_", 1)[0]].append(row)
    return dict(overall=comparisons(rows),
                datasets={k: comparisons(v) for k,v in by_dataset.items()},
                configurations={k: comparisons(v) for k,v in by_graph.items()},
                seeds={k: comparisons(v) for k,v in by_seed.items()},
                seed_mean_gain_sd_pp=(stdev(comparisons(v)["fixed_budget_effect"]["mean_gain_pp"]
                                      for v in by_seed.values()) if len(by_seed) > 1 else None),
                verification_answers=sum(r["verification_answers"] for r in rows),
                verification_seconds=sum(r["verification_seconds"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--partial", action="store_true", help="Allow an explicitly partial report")
    args = parser.parse_args()
    planned = [row["id"] for row in load(REFS / "manifest.json")["jobs"]]
    found = [name for name in planned if (args.out / name / "final" / "index.json").is_file()]
    missing = sorted(set(planned)-set(found))
    if missing and not args.partial:
        parser.error(f"{len(missing)} of 52 jobs are missing. Use --partial for an interim report.")
    rows = [run(name, args.out, "audit") for name in found]
    report = dict(expected=len(planned), audited=len(rows), missing=missing, rows=rows,
                  development=summarize([r for r in rows if r["seed"] == 31]),
                  repeated_seeds=summarize([r for r in rows if r["seed"] != 31]),
                  caveat="Thresholds and repeated seeds on the same benchmarks are related observations.")
    save(args.out / "scientific_report.json", report)
    print(f"{len(rows)}/{len(planned)} audited: {args.out / 'scientific_report.json'}")
