from __future__ import annotations

import json
import time
from pathlib import Path
import argparse


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--progress-dir", default="results/local")
args = parser.parse_args()
request = ROOT / args.progress_dir / "STOP_AFTER_CURRENT"
request.parent.mkdir(parents=True, exist_ok=True)
request.write_text(json.dumps({"requested_utc": time.time(), "mode": "finish_active_then_stop"}), encoding="utf-8")
print(json.dumps({"status": "stop_requested", "request": str(request),
                  "note": "The scheduler will finish active experiments, checkpoint their atomic shards, then stop resumably."}))
