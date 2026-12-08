#!/usr/bin/env bash
set -euo pipefail

repo=/home/sahil/GraphCR-V1-Validation
python=/home/sahil/GraphCR-Reproduction/.venv-cloud/bin/python
results=/home/sahil/GraphCR-V1-Validation-results
commit=${1:?verified commit required}
started=${2:?boot request epoch required}
deadline=${3:?authorized deadline epoch required}
rate=${4:?conservative compute rate required}
budget=${5:?authorized budget required}

now=$(date +%s)
deadline_by_budget=$(awk -v t="$started" -v r="$rate" -v b="$budget" 'BEGIN { print int(t+b*3600/r) }')
if (( deadline_by_budget < deadline )); then deadline=$deadline_by_budget; fi
(( deadline - now > 600 ))
cd "$repo"
test "$(runuser -u sahil -- git rev-parse HEAD)" = "$commit"
test -z "$(runuser -u sahil -- git diff HEAD --name-only)"
runuser -u sahil -- "$python" -B -m research.v1_validation.schedule research/v1_validation/cloud_manifest.json --check-manifest
for dataset in settlements cora; do
    runuser -u sahil -- env PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$python" -B research/v1_validation/benchmark/run.py --dataset "$dataset" --seed 31 --preflight
done
install -d -o sahil -g sahil "$results"
available_kb=$(df -Pk "$results" | awk 'END {print $4}')
(( available_kb >= 2097152 ))

# Launch exclusively on the research VM after the boot guard masked prior units.
cat >/etc/systemd/system/graphcr-v1-validation.service <<UNIT
[Unit]
Description=GraphCR frozen V1 research scheduler
After=network-online.target
OnSuccess=graphcr-v1-validation-finalize.service
OnFailure=graphcr-v1-validation-finalize.service
StartLimitIntervalSec=180
StartLimitBurst=3
[Service]
Type=simple
User=sahil
WorkingDirectory=$repo
Environment=PYTHONHASHSEED=0
ExecStart=$python -B -u -m research.v1_validation.schedule $repo/research/v1_validation/cloud_manifest.json --out $results --artifact-root $repo --commit $commit --started-at $started --deadline $deadline --rate $rate --budget $budget
Restart=on-abnormal
RestartSec=5
TimeoutStopSec=30
KillMode=control-group
[Install]
WantedBy=multi-user.target
UNIT

cat >/etc/systemd/system/graphcr-v1-validation-finalize.service <<UNIT
[Unit]
Description=Summarize GraphCR V1 validation and power off
[Service]
Type=oneshot
WorkingDirectory=$repo
ExecStart=/bin/bash $repo/research/v1_validation/finalize.sh $python $results $commit $deadline
TimeoutStartSec=240
UNIT
systemctl daemon-reload
systemctl enable --now graphcr-v1-validation.service
systemctl show graphcr-v1-validation.service -p MainPID -p ActiveState