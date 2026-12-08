#!/bin/bash
# Run after hash-verified transfer on the authorized, already-started VM.
set -euo pipefail
deadline=$1
budget=$2
root=/home/sahil/GraphCR-Reproduction
out=$root/research/v2/development
python=$root/.venv-cloud/bin/python
cd "$root"
"$python" - "$deadline" "$budget" "$out" <<'PY'
import json, pathlib, shutil, sys, time
deadline, budget = float(sys.argv[1]), float(sys.argv[2])
out = pathlib.Path(sys.argv[3])
r = json.loads((out/'feasibility_summary.json').read_text())
price = (12*.03319155+64*.004446)*(deadline-time.time())/3600
if not r['passed']:
    raise SystemExit('Feasibility gate failed')
if not 120 < deadline-time.time() or not 0 < price <= budget:
    raise SystemExit('Insufficient time or authorized compute budget')
if shutil.disk_usage(out).free < max(3*2**30, 10*r['total_cache_bytes']):
    raise SystemExit('Insufficient retained disk capacity')
PY
for original in graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service; do
    state=$(systemctl show "$original" -p ActiveState --value)
    case "$state" in active|activating|deactivating) exit 1 ;; esac
done
systemctl list-timers --all --no-pager
systemctl stop graphcr-deadline-finalize.timer
systemctl disable graphcr-deadline-finalize.timer
if systemctl is-active --quiet graphcr-v2.service; then
    exit 0
fi
shutdown_calendar=$(date -u -d "@$deadline" '+%Y-%m-%d %H:%M:%S UTC')
cat > /etc/systemd/system/graphcr-v2.service <<EOF
[Unit]
Description=GraphCR V2 staged development and frozen repeated-seed validation
OnSuccess=graphcr-v2-finalize.service
OnFailure=graphcr-v2-finalize.service
[Service]
Type=simple
User=sahil
WorkingDirectory=$root
Environment=PYTHONHASHSEED=0
ExecStart=$python -B $root/research/v2/campaign.py --out $out --deadline $deadline
KillMode=control-group
TimeoutStopSec=45
EOF
cat > /etc/systemd/system/graphcr-v2-finalize.service <<EOF
[Unit]
Description=Preserve V2 artifacts and power off the retained VM
After=graphcr-v2.service
[Service]
Type=oneshot
ExecStart=/bin/bash $root/research/v2/cloud_finalize.sh
EOF
cat > /etc/systemd/system/graphcr-v2-deadline.timer <<EOF
[Unit]
Description=Authorized GraphCR V2 cloud deadline
[Timer]
OnCalendar=$shutdown_calendar
AccuracySec=1s
Persistent=true
Unit=graphcr-v2-finalize.service
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now graphcr-v2-deadline.timer
systemctl start graphcr-v2.service
systemctl show graphcr-v2.service -p ActiveState -p MainPID -p OnSuccess -p OnFailure
systemctl list-timers graphcr-v2-deadline.timer --no-pager

