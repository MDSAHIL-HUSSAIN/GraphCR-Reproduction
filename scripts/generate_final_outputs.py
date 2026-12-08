from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def load_completed() -> list[dict]:
    records: dict[str, dict] = {}
    for root in (ROOT / "results" / "local" / "shards", ROOT / "results" / "cloud" / "shards"):
        for path in root.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("execution_status") == "completed":
                records[path.stem] = record
    return list(records.values())


def main() -> None:
    records = load_completed()
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        for target in record.get("paper_targets", []):
            key = (target["group"], record.get("dataset"), record.get("threshold"),
                   record.get("baseline_method"), record.get("feature_combination"),
                   record.get("selection_strategy"), record.get("labeling_budget"), record.get("noise_ratio"))
            grouped[key].append(record)
    rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        metrics = [float(item["f1"]) for item in values if item.get("f1") is not None]
        times = [float(item.get("runtime_seconds", item.get("elapsed_seconds", 0))) for item in values]
        rows.append({
            "group": key[0], "dataset": key[1], "threshold": key[2], "baseline_method": key[3],
            "feature_combination": key[4], "selection_strategy": key[5], "labeling_budget": key[6],
            "noise_ratio": key[7], "repetitions": len(values),
            "f1_mean": statistics.fmean(metrics) if metrics else None,
            "f1_std": statistics.stdev(metrics) if len(metrics) > 1 else 0 if metrics else None,
            "runtime_seconds_mean": statistics.fmean(times) if times else None,
        })
    aggregated = ROOT / "results" / "aggregated" / "paper_results.csv"
    aggregated.parent.mkdir(parents=True, exist_ok=True)
    with aggregated.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_groups = {"E02": "figure_04", "E03": "figure_05", "E04F6": "figure_06_perfect_oracle",
                     "E05": "figure_07_reproducible_methods", "E07": "figure_09"}
    for group, filename in figure_groups.items():
        subset = [row for row in rows if row["group"] == group and row["f1_mean"] is not None]
        data_path = figures / f"{filename}_data.csv"
        with data_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(subset)
        if not subset:
            continue
        labels = [f"{row['dataset']}:{row['threshold']}" for row in subset]
        values = [row["f1_mean"] for row in subset]
        fig, ax = plt.subplots(figsize=(max(10, len(subset) * 0.12), 5))
        ax.plot(range(len(values)), values, marker=".", linewidth=0.8)
        ax.set_ylim(0, 1); ax.set_ylabel("Micro F1"); ax.set_title(f"{group} reproduced configurations")
        step = max(1, len(labels) // 20)
        ax.set_xticks(range(0, len(labels), step), labels[::step], rotation=70, ha="right", fontsize=7)
        fig.tight_layout(); fig.savefig(figures / f"{filename}.png", dpi=180); fig.savefig(figures / f"{filename}.svg")
        plt.close(fig)

    e05_methods = {row["baseline_method"] for row in rows if row["group"] == "E05"}
    e06_status = {
        "status": "blocked_partial" if len(e05_methods) < 10 else "ready",
        "available_methods": sorted(str(item) for item in e05_methods),
        "required_methods": ["clip", "mscd_ap", "mscd_slink", "mscd_clink", "mscd_alink",
                             "err_louvain", "err_louvain_sim", "graphcr"],
        "reason": "Bayesian Figure 8 is not claimed complete until all official E05 baselines are reproduced.",
    }
    (ROOT / "results" / "comparisons").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "comparisons" / "e06_status.json").write_text(json.dumps(e06_status, indent=2), encoding="utf-8")
    print(json.dumps({"completed_records": len(records), "aggregated_rows": len(rows),
                      "figures": list(figure_groups.values()), "e06": e06_status}, indent=2))


if __name__ == "__main__":
    main()
