from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor" / "graphCR"))


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")


def environment_report() -> dict:
    report = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count()}
    for module in ["numpy", "pandas", "sklearn", "networkx", "scipy"]:
        try:
            imported = __import__(module); report[module] = imported.__version__
        except Exception as exc:
            report[module] = f"unavailable: {exc}"
    return report


def primary_group(exp: dict) -> str:
    if exp.get("group"):
        return exp["group"]
    targets = exp.get("paper_targets") or []
    return targets[0]["group"] if targets else "LOCAL"


def run_graphcr(exp: dict, smoke: bool, artifact_dir: Path | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    from graphCR.evaluation import al_famer
    if artifact_dir is None:
        artifact_dir = ROOT / "results" / "raw"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = exp.get("experiment_id", primary_group(exp).lower())
    output = artifact_dir / f"{artifact_stem}_legacy.tsv"
    initial = artifact_dir / f"{artifact_stem}_initial.tsv"
    budget = min(40, exp["labeling_budget"]) if smoke else exp["labeling_budget"]
    bootstrap_models = 2 if smoke else exp["bootstrap_classifier_count"]
    start = time.perf_counter()
    result = al_famer.evaluate(
        input_folder=str(ROOT / exp["input_graph"]), features=list(exp.get("graph_features") or []),
        edge_features=list(exp.get("edge_features") or []), model_type="random_forest",
        selection_strategy=exp.get("selection_strategy") or "bootstrap",
        initial_training=exp.get("initial_training_size", 20), total_budget=budget, min_cluster_size=2,
        increment_budget=exp.get("iteration_budget", 20),
        is_edge_wise=True, output=str(output), output_2=str(initial), error_edge_ratio=exp.get("noise_ratio", 0.0),
        use_gpt=0, random_seed=exp["seed"], bootstrap_models=bootstrap_models, enable_plots=False,
    )
    result["runtime_seconds"] = time.perf_counter() - start
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphCR manifest runner")
    parser.add_argument("--config", default="configs/experiment_manifest.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--group", action="append")
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--batch-count", type=int, default=1)
    parser.add_argument("--max-experiments", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    manifest_path = ROOT / args.config
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    state_path = ROOT / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"completed": {}, "failed": {}, "running": {}, "environment": environment_report()}
    if args.validate_only:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_datasets.py")], check=True); return
    allowed_groups = set(args.group or [])
    runnable = []
    for exp in manifest["experiments"]:
        if allowed_groups and exp["group"] not in allowed_groups: continue
        if exp["status"] != "pending": continue
        if int(exp["configuration_hash"], 16) % args.batch_count != args.batch_index: continue
        completed = state["completed"].get(exp["experiment_id"])
        if args.resume and completed and completed.get("configuration_hash") == exp["configuration_hash"]: continue
        runnable.append(exp)
    if args.max_experiments: runnable = runnable[:args.max_experiments]
    failed_this_run = []
    for exp in runnable:
        eid = exp["experiment_id"]
        state["running"][eid] = {"started": time.time(), "configuration_hash": exp["configuration_hash"]}; atomic_json(state_path, state)
        try:
            group = primary_group(exp)
            if group == "E01":
                result = {"status": "delegated_to_dataset_validator"}
            elif exp.get("baseline_method") == "graphcr" or str(exp.get("baseline_method", "")).startswith("graphcr_"):
                result = run_graphcr(exp, args.smoke)
            else:
                raise NotImplementedError(f"Runner for {exp.get('baseline_method')} is not available")
            record = {**exp, **result, "execution_status": "completed", "source_commit": "68c0df6c774b2ff08edc9ae2491301deb00cc583"}
            append_jsonl(ROOT / "results" / "raw" / f"{group.lower()}.jsonl", record)
            state["completed"][eid] = {"finished": time.time(), "configuration_hash": exp["configuration_hash"]}
        except Exception as exc:
            failure = {**exp, "execution_status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
            append_jsonl(ROOT / "logs" / "failures.jsonl", failure)
            state["failed"][eid] = {"finished": time.time(), "error": str(exc), "configuration_hash": exp["configuration_hash"]}
            failed_this_run.append(eid)
        finally:
            state["running"].pop(eid, None); atomic_json(state_path, state)
    print(json.dumps({"selected": len(runnable), "completed_total": len(state["completed"]), "failed_total": len(state["failed"]), "state": str(state_path)}, indent=2))
    if failed_this_run:
        raise SystemExit(f"{len(failed_this_run)} selected experiment(s) failed: {', '.join(failed_this_run)}")


if __name__ == "__main__":
    main()
