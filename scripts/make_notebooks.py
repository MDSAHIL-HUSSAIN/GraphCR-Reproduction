from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
PAPER = "Victor Christen, Daniel Obraczka, Marvin Hofer, Martin Franke, and Erhard Rahm. Graph Metrics-driven Record Cluster Repair meets LLM-based active learning. ACM JDIQ 17(2), Article 7, June 2025. https://doi.org/10.1145/3735511"

NOTEBOOKS = [
    ("00_Reproduction_Overview.ipynb", "GraphCR | 00 - Reproduction Overview & Dataset Audit", ["E01"]),
    ("01_Graph_Metrics.ipynb", "GraphCR | 01 - Graph Metrics & Feature Ablation", ["E02"]),
    ("02_Active_Learning.ipynb", "GraphCR | 02 - Cluster-Aware Active Learning", ["E03"]),
    ("03_Perfect_Oracle.ipynb", "GraphCR | 03 - Perfect Oracle Evaluation", ["E04T4", "E04F6"]),
    ("04_Baseline_Comparison.ipynb", "GraphCR | 04 - Baseline & Bayesian Comparison", ["E05", "E06"]),
    ("05_Robustness_Runtime.ipynb", "GraphCR | 05 - Noise Robustness & Runtime", ["E07", "E08"]),
    ("06_Final_Report.ipynb", "GraphCR | 06 - Final Results & Reproduction Report", []),
]

BOOTSTRAP_CELL = """from pathlib import Path
import atexit, importlib, json, os, platform, shutil, subprocess, sys, zipfile

IS_KAGGLE = Path('/kaggle/working').exists()
EXTRACTED_DATA = False
if IS_KAGGLE:
    input_root = Path('/kaggle/input')
    preferred = input_root / 'graphcr-reproduction-input'
    candidates = [preferred] if preferred.exists() else []
    if input_root.exists():
        candidates.extend(p.parent for p in input_root.rglob('run_all.py'))
        candidates.extend(p.parent for p in input_root.rglob('graphcr_project.zip'))
    SOURCE = next((p for p in candidates if p.exists()), None)
    if SOURCE is None:
        mounted = [str(p) for p in input_root.rglob('*')][:100] if input_root.exists() else []
        raise FileNotFoundError(
            'The graphcr-reproduction-input dataset is not mounted. '
            f'Visible /kaggle/input entries: {mounted}'
        )
    ROOT = Path('/kaggle/working/graphcr')
    if ROOT.exists():
        shutil.rmtree(ROOT)
    archive = SOURCE / 'graphcr_project.zip'
    if archive.exists():
        ROOT.mkdir(parents=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT)
        EXTRACTED_DATA = (ROOT / 'data').exists()
    else:
        def ignore_top_level_data(directory, names):
            return {'data'} if Path(directory) == SOURCE and 'data' in names else set()
        shutil.copytree(SOURCE, ROOT, ignore=ignore_top_level_data)
        (ROOT / 'data').symlink_to(SOURCE / 'data', target_is_directory=True)
else:
    SOURCE = Path.cwd()
    ROOT = SOURCE

for relative in ('results/tables', 'results/raw', 'checkpoints', 'logs', 'reports'):
    (ROOT / relative).mkdir(parents=True, exist_ok=True)

def cleanup_extracted_input():
    if EXTRACTED_DATA and (ROOT / 'data').exists():
        shutil.rmtree(ROOT / 'data')

atexit.register(cleanup_extracted_input)

print({'source': str(SOURCE), 'working_root': str(ROOT), 'python': sys.version,
       'platform': platform.platform(), 'cpu_count': os.cpu_count()})
"""

DEPENDENCY_CELL = """required = {
    'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy',
    'sklearn': 'scikit-learn', 'networkx': 'networkx',
    'matplotlib': 'matplotlib', 'seaborn': 'seaborn', 'yaml': 'PyYAML'
}
missing = [package for module, package in required.items()
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
versions = {}
for module in required:
    imported = importlib.import_module(module)
    versions[module] = getattr(imported, '__version__', 'unknown')
print({'dependency_versions': versions, 'installed_missing': missing})
"""


def build(name: str, title: str, groups: list[str], batch_count: int = 32, batch_index: int = 0) -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"].update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}})
    scope = ", ".join(groups) if groups else "validated outputs from all experiment groups"
    nb["cells"] = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n**Paper:** {PAPER}\n\n**Official source:** https://github.com/vicolinho/graphCR\n\n**Objective:** Execute and document {scope} with a zero-cost perfect oracle. Proprietary LLM experiments are excluded unless provenance-verifiable cached predictions exist."),
        nbf.v4.new_markdown_cell("## Table of contents\n\n1. Research overview\n2. Environment and hardware\n3. Dataset acquisition and verification\n4. Original methodology\n5. Experimental configuration\n6. Full experiment execution\n7. Evaluation results\n8. Published vs. reproduced comparison\n9. Reproduction status\n10. Saved artifacts and resume information"),
        nbf.v4.new_code_cell(BOOTSTRAP_CELL),
        nbf.v4.new_code_cell(DEPENDENCY_CELL),
        nbf.v4.new_markdown_cell("## 3. Dataset acquisition and verification\n\nInputs are immutable. Dataset validation records checksums, records, sources, graph vertices/edges/components, similarity distributions, ground-truth pair counts, and initial micro precision/recall/F1."),
        nbf.v4.new_code_cell("subprocess.run([sys.executable, str(ROOT/'scripts'/'validate_datasets.py')], cwd=ROOT, check=True)"),
        nbf.v4.new_markdown_cell("## 4. Original methodology\n\nGraphCR computes graph metrics, selects record pairs using bootstrap uncertainty (and optionally component-size/diversity weighting), labels only selected pairs with the perfect oracle, trains the original Random Forest search, and applies the support-based iterative cluster resolution algorithm unchanged."),
        nbf.v4.new_code_cell("import yaml\nmanifest=yaml.safe_load((ROOT/'configs'/'experiment_manifest.yaml').read_text())\nselected=[e for e in manifest['experiments'] if e['group'] in " + repr(groups) + "] if " + repr(bool(groups)) + " else manifest['experiments']\nprint({'selected_rows':len(selected),'statuses':{s:sum(e['status']==s for e in selected) for s in sorted(set(e['status'] for e in selected))}})"),
        nbf.v4.new_markdown_cell("## 6. Full experiment execution\n\nExecution resumes at repetition boundaries. Every result row includes a configuration hash and source commit. Missing or failed results remain explicit."),
    ]
    if groups:
        command = "[sys.executable, str(ROOT/'run_all.py'), '--config', 'configs/experiment_manifest.yaml', '--resume', '--batch-count', os.environ.get('GRAPHCR_BATCH_COUNT'," + repr(str(batch_count)) + "), '--batch-index', os.environ.get('GRAPHCR_BATCH_INDEX'," + repr(str(batch_index)) + ")" + "".join(f", '--group', '{g}'" for g in groups) + "]"
        nb["cells"].append(nbf.v4.new_code_cell(f"cmd={command}\nprint(' '.join(cmd))\nsubprocess.run(cmd, cwd=ROOT, check=True)"))
    else:
        nb["cells"].append(nbf.v4.new_code_cell("subprocess.run([sys.executable, str(ROOT/'scripts'/'generate_report.py')], cwd=ROOT, check=True)"))
    nb["cells"].extend([
        nbf.v4.new_markdown_cell("## 7. Evaluation results\n\nThe following cell reports only saved artifacts; it does not infer completion from source availability."),
        nbf.v4.new_code_cell("for path in sorted((ROOT/'results').rglob('*')):\n    if path.is_file(): print(path.relative_to(ROOT), path.stat().st_size)"),
        nbf.v4.new_markdown_cell("## 8. Published vs. reproduced comparison\n\nPublished proprietary-LLM values are reference-only. Reproduced values require an execution artifact with a matching configuration hash. Differences are reported without tuning to the paper."),
        nbf.v4.new_markdown_cell("## 9. Reproduction status\n\nBlocked rows identify missing feature definitions, missing baseline source, or WDC preparation dependencies. The project must not be called complete while any required zero-cost row is blocked, failed, or pending."),
        nbf.v4.new_code_cell("state_path=ROOT/'run_state.json'\nprint(state_path.read_text() if state_path.exists() else 'No run state yet')"),
        nbf.v4.new_markdown_cell("## 10. Saved artifacts and resume information\n\nOutputs are written under `/kaggle/working` or the project `results/`, `checkpoints/`, `logs/`, and `reports/` directories. Resume with the same manifest and `--resume`; configuration hashes prevent stale artifact reuse."),
    ])
    nbf.write(nb, ROOT / "notebooks" / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-count", type=int, default=32)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    selected = [item for item in NOTEBOOKS if not args.only or item[0] in set(args.only)]
    for item in selected:
        build(*item, batch_count=args.batch_count, batch_index=args.batch_index)
    print(json.dumps({"notebooks": [name for name, _, _ in selected], "batch_count": args.batch_count, "batch_index": args.batch_index}, indent=2))
