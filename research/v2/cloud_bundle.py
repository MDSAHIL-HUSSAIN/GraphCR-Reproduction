"""Package only V2 caches and the frozen artifacts used on the existing VM."""
import argparse
import tarfile
from pathlib import Path

import repeated
import run
from inputs import MANIFEST, RAW, RELEASE, ROOT, file_hash, jobs, read_json


def build(destination, out):
    preflight = read_json(out/"feasibility_summary.json")
    if not preflight["passed"] or preflight["implementation"] != run.code_hash():
        raise ValueError("V2 does not have a matching successful feasibility gate")
    if out.resolve() != run.OUT:
        raise ValueError("Expected the default V2 development cache location")
    sources = {RELEASE, MANIFEST, repeated.CONFIRM/"manifest.json", out/"feasibility_summary.json"}
    sources.update(p for p in run.HERE.iterdir() if p.suffix in (".py", ".json", ".md", ".sh"))
    for job in jobs():
        name = job["id"]
        sources.update([RAW/f"{name}.artifacts.json", RAW/f"{name}.json",
                        out/name/"cache.json", out/name/"feasibility.json", out/name/"evidence.npz"])
    for job in repeated.manifest():
        sources.update(repeated.artifacts(job).values())
    with run.atomic_file(destination) as tmp, tarfile.open(tmp, "w:gz", compresslevel=2) as archive:
        for source in sorted(sources):
            archive.add(source, arcname=source.relative_to(ROOT).as_posix(), recursive=False)
    print(file_hash(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.destination.resolve(), run.OUT)

