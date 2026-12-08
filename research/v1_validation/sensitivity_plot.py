"""Render observed sensitivity curves from independently scored paired rows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def plot(source, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    grouped = defaultdict(lambda: defaultdict(dict))
    encountered_levels = defaultdict(dict)
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            phase = "development" if int(row["seed"]) == 31 else "previously exposed repeated seeds"
            family = phase, row["family"]
            coordinate = -1 if row["variant"].endswith("_low") else 1
            encountered_levels[family][coordinate] = float(row["level"])
            grouped[family][row["graph_id"]][coordinate] = float(row["delta_vs_frozen_robust_pp"])
    if not grouped:
        raise ValueError("No sensitivity trials available")
    out = output.with_suffix("")
    n = len(grouped)
    figure, axes = plt.subplots((n + 1) // 2, 2, squeeze=False, layout="constrained",
                                figsize=(10.5, 3.4 * ((n + 1) // 2)))
    for axis, ((phase, name), graphs) in zip(axes.flat, sorted(grouped.items())):
        for points in graphs.values():
            xy = list(points.items()) + [(0, 0.0)]
            xy.sort()
            axis.plot(*zip(*xy), color="#7b93a8", alpha=0.25, lw=0.65)
        stats = []
        for x, level in sorted(encountered_levels[(phase, name)].items()):
            values = [points[x] for points in graphs.values() if x in points]
            lo, hi = np.quantile(values, [0.25, 0.75])
            stats.append((x, median(values), lo, hi, len(values), level))
        stats.append((0, 0.0, 0.0, 0.0, len(graphs), "Frozen"))
        stats.sort()
        xs, y, low, high, ns, labels = map(list, zip(*stats))
        axis.plot(xs, y, marker="o", color="#005a69", lw=2, label="Median paired change")
        axis.fill_between(xs, low, high, color="#005a69", alpha=0.15, label="Observed interquartile interval")
        axis.axhline(0, color="#222222", lw=0.8)
        axis.set_xticks(xs, [f"{label}\n(n={nobs})" for nobs, label in zip(ns, labels)])
        axis.set(xlim=(-1.2, 1.2), ylabel="Î” pairwise F1 (percentage points)", title=f"{name.replace('_', ' ')}\n{phase}")
        axis.grid(axis="y", alpha=0.22)
    for axis in list(axes.flat)[n:]:
        axis.set_axis_off()
    axes.flat[0].legend(loc="best", frameon=False, fontsize=8)
    figure.suptitle("Sensitivity of V1 to prespecified perturbations")
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)


if __name__ == "__main__":
    main()
