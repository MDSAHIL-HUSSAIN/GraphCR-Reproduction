#!/bin/bash
set -euo pipefail
deadline=$1
budget=$2
rate=$3
root=/home/sahil/GraphCR-Reproduction
src=$root/research/active_acquisition
refs=$src/cloud_reference
out=$src/cloud_runs
python=$root/.venv-cloud/bin/python
cd "$root"
if systemctl is-active --quiet graphcr-cpal.service; then
    exit 0
fi
for unit in graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service graphcr-v2.service; do
    state=$(systemctl show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) echo "Active conflicting service: $unit" >&2; exit 1;; esac
done
runuser -u sahil -- env PYTHONHASHSEED=0 "$python" - "$deadline" "$budget" "$rate" "$refs" <<'PY'
import pathlib, shutil, sys, time
sys.path.insert(0, "research/active_acquisition")
from experiment import HERE, ROOT, input_hash, load, plan
from run_confirmation import digest
from cloud_worker import graph_directory, graph_input_hash
deadline, budget, rate = map(float, sys.argv[1:4])
remain = deadline-time.time()
if not 180 < remain or remain*rate/3600 > budget:
    raise SystemExit("Cloud authorization does not cover the remaining window")
if shutil.disk_usage(ROOT).free < 6 * 2**30:
    raise SystemExit("Less than 6 GiB free on the retained disk")
refs = pathlib.Path(sys.argv[4])
manifest = load(refs/"manifest.json")
for n, sha in manifest["sources"].items():
    if digest(HERE/n) != sha:
        raise SystemExit(f"CPAL source checksum mismatch: {n}")
local = {r["id"]:r for r in plan()}
for item in manifest["jobs"]:
    ref = refs/item["id"]/"baseline.json"
    if digest(ref) != item["baseline_sha256"]:
        raise SystemExit(f"Baseline checksum mismatch: {item['id']}")
    obj = load(ref)
    cached = obj["cached_features_sha256"]
    if cached is not None and digest(ref.with_name("filtered.jsonl.gz")) != cached:
        raise SystemExit(f"Feature checksum mismatch: {item['id']}")
    if item["seed"] == 31:
        job, host = obj["job"], local[item["id"]]
        deps = ("numpy", "networkx", "scipy", "scikit-learn")
        if job["code"] != host["code"] or any(job["software"][k] != host["software"][k] for k in deps):
            raise SystemExit(f"Guest GraphCR/V1 source or scientific dependencies differ: {item['id']}")
        if graph_input_hash(graph_directory(job, refs)) != job["input_graph_checksum"]:
            raise SystemExit(f"Benchmark graph checksum mismatch: {item['id']}")
PY
install -d -o sahil -g sahil "$out"
systemctl disable --now graphcr-deadline-finalize.timer
calendar=$(date -u -d "@$deadline" '+%Y-%m-%d %H:%M:%S UTC')
cat >/etc/systemd/system/graphcr-cpal.service <<EOF
[Unit]
Description=GraphCR CPAL with frozen V1, 52 end-to-end experiments
OnSuccess=graphcr-cpal-finalize.service
OnFailure=graphcr-cpal-finalize.service
[Service]
User=sahil
Type=simple
WorkingDirectory=$root
Environment=PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 GRAPHCR_INNER_JOBS=1
ExecStart=$python -B -u $src/cloud_campaign.py --references $refs --out $out --deadline $deadline --rate $rate --budget $budget
KillMode=control-group
TimeoutStopSec=25
EOF
cat >/etc/systemd/system/graphcr-cpal-finalize.service <<EOF
[Unit]
Description=Validate and preserve CPAL outputs and shut down the retained VM
[Service]
Type=oneshot
ExecStart=/bin/bash $src/cloud_finalize.sh $deadline
EOF
cat >/etc/systemd/system/graphcr-cpal-deadline.timer <<EOF
[Unit]
Description=Authorized CPAL compute deadline
[Timer]
OnCalendar=$calendar
AccuracySec=1s
Persistent=true
Unit=graphcr-cpal-finalize.service
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now graphcr-cpal-deadline.timer
systemctl start graphcr-cpal.service
systemctl show graphcr-cpal.service -p MainPID -p ActiveState -p OnSuccess -p OnFailure
systemctl list-timers graphcr-cpal-deadline.timer --no-pager

