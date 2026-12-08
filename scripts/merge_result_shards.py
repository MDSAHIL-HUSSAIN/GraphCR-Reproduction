from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()
    target = Path(args.target)
    records: dict[str, dict] = {}
    for path in [target, *(Path(item) for item in args.sources)]:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            experiment_id = record["experiment_id"]
            previous = records.get(experiment_id)
            if previous and previous.get("configuration_hash") != record.get("configuration_hash"):
                raise ValueError(f"Conflicting configuration hashes for {experiment_id}")
            records[experiment_id] = record
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(records[key], sort_keys=True) + "\n" for key in sorted(records)), encoding="utf-8")
    print(json.dumps({"target": str(target), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
