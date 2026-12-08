from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-cloud" / "bin" / "python"


def run(script: str, *args: str) -> None:
    subprocess.run([str(PYTHON), str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def main() -> None:
    progress = json.loads((ROOT / "results" / "cloud" / "progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "complete":
        print(f"GraphCR campaign status is {progress.get('status')}; paper follow-up remains resumable and was not started")
        return
    run("materialize_e01_validation.py")
    run("run_baseline_campaign.py", "--workers", "12", "--max-retries", "1")
    run("generate_final_outputs.py")
    run("audit_full_reproduction_scope.py")


if __name__ == "__main__":
    main()
