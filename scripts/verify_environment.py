from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import networkx
import numpy
import pandas
import scipy
import sklearn


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--output", default=str(ROOT / "environment" / "environment_report.json"))
args = parser.parse_args()
report = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "processor": platform.processor(),
    "cpu_count": os.cpu_count(),
    "numpy": numpy.__version__,
    "pandas": pandas.__version__,
    "scipy": scipy.__version__,
    "scikit_learn": sklearn.__version__,
    "networkx": networkx.__version__,
    "paper_reference": {"scikit_learn": "1.1.2", "networkx": "2.8.2", "cpu": "AMD Ryzen 7 PRO 7840U, 8 cores", "ram_gb": 32},
}
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
