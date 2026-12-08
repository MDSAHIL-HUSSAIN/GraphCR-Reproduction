#!/bin/bash
set -euo pipefail
root=/home/sahil/GraphCR-Reproduction
src=$root/research/classifier_replacement
refs=$root/research/active_acquisition/cloud_reference
deadline=$1
rate=$2
budget=$3
soft=$((deadline-300))
remaining=$((deadline-$(date +%s)))
test "$remaining" -gt 600
awk -v s="$remaining" -v r="$rate" -v b="$budget" 'BEGIN { exit !(s*r/3600 <= b) }'
for unit in graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service graphcr-cpal.service graphcr-cpal-finalize.service graphcr-v2.service; do
    if systemctl is-active --quiet "$unit"; then
        echo "Conflicting service: $unit" >&2
        exit 1
    fi
done
install -d -o sahil -g sahil "$src/cloud_runs"
cd "$root"
if runuser -u sahil -- .venv-cloud/bin/python -m pip --version >/dev/null 2>&1; then
    runuser -u sahil -- .venv-cloud/bin/python -m pip install --no-deps --target "$src/deps" -r "$src/requirements.txt"
else
    runuser -u sahil -- /home/sahil/.local/bin/uv pip install --python .venv-cloud/bin/python --no-deps --target "$src/deps" -r "$src/requirements.txt"
fi
runuser -u sahil -- env PYTHONPATH="$src/deps" .venv-cloud/bin/python "$src/campaign.py" --refs "$refs" --bundle "$src/bundle" --out "$src/cloud_runs" --preflight
cat >/etc/systemd/system/graphcr-classifiers.service <<EOF
[Unit]
Description=GraphCR fixed-ledger classifier replacement across 52 original jobs
OnSuccess=graphcr-classifiers-finalize.service
OnFailure=graphcr-classifiers-finalize.service
[Service]
Type=simple
User=sahil
WorkingDirectory=$root
Environment=PYTHONPATH=$src/deps PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 GRAPHCR_INNER_JOBS=1
ExecStart=$root/.venv-cloud/bin/python -B -u $src/campaign.py --refs $refs --bundle $src/bundle --out $src/cloud_runs --deadline $soft --rate $rate
KillMode=control-group
TimeoutStopSec=20
EOF
cat >/etc/systemd/system/graphcr-classifiers-finalize.service <<EOF
[Unit]
Description=Audit fixed-ledger partitions and power off
[Service]
Type=oneshot
Environment=PYTHONPATH=$src/deps PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ExecStart=/bin/bash $src/finalize.sh $soft
EOF
calendar=$(date -u -d "@$soft" '+%Y-%m-%d %H:%M:%S UTC')
cat >/etc/systemd/system/graphcr-classifiers-deadline.timer <<EOF
[Unit]
Description=Fixed-ledger audit and shutdown deadline
[Timer]
OnCalendar=$calendar
AccuracySec=1s
Unit=graphcr-classifiers-finalize.service
EOF
systemctl daemon-reload
systemctl start graphcr-classifiers-deadline.timer
systemctl start graphcr-classifiers.service
systemctl show graphcr-classifiers.service -p MainPID -p ActiveState
