"""Publish audit summaries on a dedicated results branch using a temporary Git index."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def publish(base, branch, report_dir, remote="origin"):
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(scratch) / "index"),
                   GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, env=env, text=True).strip()
        git("read-tree", base)
        files = sorted(file for file in report_dir.iterdir()
                       if file.is_file() and file.suffix in {".md", ".csv", ".json", ".png", ".pdf"})
        if not files:
            raise ValueError("No audited report files to publish")
        for file in files:
            relative = file.name if file.name == "RESEARCH_STATUS.md" else f"research/reports/{file.name}"
            blob = git("hash-object", "-w", str(file.resolve()))
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{relative}")
        tree = git("write-tree")
        tip = git("ls-remote", remote, f"refs/heads/{branch}").split()
        parent = base
        if tip:
            git("fetch", "--quiet", remote, f"refs/heads/{branch}")
            parent = tip[0]
            subprocess.run(["git", "merge-base", "--is-ancestor", base, parent], cwd=root, check=True)
        commit = git("-c", "user.name=GraphCR validation", "-c",
                     "user.email=142146370+MDSAHIL-HUSSAIN@users.noreply.github.com",
                     "commit-tree", tree, "-p", parent, "-m", f"Publish {branch} audit results")
        git("push", remote, f"{commit}:refs/heads/{branch}")
        print(commit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("branch")
    p.add_argument("reports", type=Path)
    p.add_argument("--remote", default="origin")
    args = p.parse_args()
    publish(args.base, args.branch, args.reports, args.remote)
