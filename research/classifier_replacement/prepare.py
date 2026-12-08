"""Package training receipts from the original frozen release."""
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"active_acquisition"), str(HERE.parent)]
from experiment import ROOT, load, save
from references import registered, RELEASE, DEV, CONFIRM
from run_confirmation import digest


def prepare(out, refs):
    out.mkdir(parents=True, exist_ok=True)
    release = load(RELEASE)
    manifest = load(refs/"manifest.json")
    if manifest["release_sha256"] != digest(RELEASE):
        raise ValueError("Reference release differs")
    confirmation = {job["id"]:job for job in load(CONFIRM/"manifest.json")["jobs"]}
    entries = {}
    counts = {}
    for item in manifest["jobs"]:
        name = item["id"]
        path = refs/name/"baseline.json"
        if digest(path) != item["baseline_sha256"]:
            raise ValueError(f"Reference checksum differs: {name}")
        baseline = load(path)
        if item["seed"] == 31:
            score = DEV/"raw"/f"{name}.json"
            artifact = DEV/"raw"/f"{name}.artifacts.json"
            for file in (score, artifact):
                registered(file, release)
            report = load(score)
            if report["config_hash"] != baseline["baseline_config_hash"]:
                raise ValueError(f"Development config differs: {name}")
            props = report["learning"]
            if load(artifact)["queried_labels"] != baseline["ledger"]:
                raise ValueError(f"Development oracle differs: {name}")
            training = None
        else:
            original = confirmation[name]
            cache = CONFIRM/"checkpoints"/original["learning_cache_key"]
            capture = cache/"graph_and_learning.jsonl.gz"
            if digest(refs/name/"filtered.jsonl.gz") != baseline["cached_features_sha256"]:
                raise ValueError(f"Filtered feature cache differs: {name}")
            for file in (capture, cache/"oracle.json.gz", cache/"learning.json", cache/"classifier.joblib"):
                registered(file, release)
            with gzip.open(capture, "rt", encoding="utf-8") as stream:
                training, = [json.loads(line) for line in stream if '"kind":"training"' in line]
            training.pop("representative_edge_rows")
            props = {"training_rows":len(training["rows"])}
            oracle = load_oracle(cache/"oracle.json.gz")
            if oracle != baseline["ledger"] or original["config_hash"] != baseline["baseline_config_hash"]:
                raise ValueError(f"Confirmation oracle or config differs: {name}")
        entries[name] = {"training":training, "properties":props}
        counts[name] = props["training_rows"]
    if len(entries) != 52:
        raise ValueError("Incomplete training receipts")
    save(out/"training.json", entries)
    source_paths = [*HERE.glob("*.py"), HERE/"protocol.json", HERE/"cloud_install.sh",
                    HERE/"requirements.txt", HERE/"finalize.sh"]
    save(out/"freeze.json", dict(reference_manifest_sha256=digest(refs/"manifest.json"),
                                  training_sha256=digest(out/"training.json"),
                                  sources={p.name:digest(p) for p in source_paths}))
    print(f"Verified {len(entries)} original ledgers, "
          f"{len(confirmation)} cached feature matrices, RF classifiers and exact training lists")
    print({name:n for name,n in counts.items() if n != 2000})


def load_oracle(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["unique_answers"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("refs", type=Path)
    args = parser.parse_args()
    prepare(args.out, args.refs)
