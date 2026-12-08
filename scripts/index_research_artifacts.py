"""Inventory retained scientific artifacts by exact byte identity."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules"}
ORIGINS = {
    "data": "Benchmark downloads and locally prepared inputs",
    "original_source": "Pinned GraphCR upstream checkout",
    "vendor": "Locally instrumented GraphCR checkout",
    "external": "External comparison algorithm checkout",
    "paper": "GraphCR paper reference",
    "results": "Original GraphCR reproduction",
    "kaggle": "Original GraphCR Kaggle execution",
    "research": "GraphCR downstream research",
    "checkpoints": "Original GraphCR reproduction",
    "logs": "Original GraphCR reproduction",
}


def snapshot_files():
    for top in ORIGINS:
        for current, dirs, files in os.walk(ROOT / top):
            dirs[:] = sorted(name for name in dirs if name not in SKIP_DIRS)
            for file in sorted(files):
                path = Path(current) / file
                if path.suffix not in {".pyc", ".lock"} and not path.is_symlink():
                    yield path


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_catalogue():
    entries = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode("utf-8").split("\0")
    publishable = set(entries)
    rows = []
    for path in snapshot_files():
        rel = path.relative_to(ROOT)
        name = rel.as_posix()
        store = "git" if name in publishable else "retained_workspace"
        experiment = "/".join(rel.parts[1:-1]) or rel.parts[0]
        rows.append({
            "path": name, "id": "sha256:" + digest(path), "bytes": path.stat().st_size,
            "origin": ORIGINS[rel.parts[0]], "experiment_path": experiment,
            "storage": store,
        })

    with (ROOT / "ARTIFACT_MANIFEST.json").open("w", encoding="utf-8", newline="\n") as out:
        out.write('{\n  "schema_version": 1,\n  "retrieval": ')
        json.dump({
            "git": "Check out the recorded Git commit and read path.",
            "retained_workspace": (
                "Copy path from the retained GraphCR-Reproduction project directory "
                "at D:/E Drive/Project/ERmodel/GraphCR-Reproduction. "
                "See DATASET_MANIFEST.json for third-party download sources. "
                "Check bytes and SHA-256 before use. Workspace access is required."
            ),
        }, out)
        out.write(',\n  "artifacts": [\n')
        out.write(",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in rows))
        out.write("\n  ]\n}\n")
    unique = {row["id"] for row in rows}
    print(f"Indexed {len(rows)} files and {len(unique)} unique content hashes.")


if __name__ == "__main__":
    write_catalogue()
