#!/bin/bash
set -uo pipefail
root=/home/sahil/GraphCR-Reproduction
src=$root/research/classifier_replacement
systemctl stop graphcr-classifiers.service
cd "$root" || exit 1
runuser -u sahil -- .venv-cloud/bin/python -B "$src/audit.py" --refs "$root/research/active_acquisition/cloud_reference" --bundle "$src/bundle" --out "$src/cloud_runs" >"$src/cloud_runs/final_audit.log" 2>&1
status=$?
printf '{"audit_exit":%d,"deadline_epoch":%s,"shutdown_requested_utc":"%s"}\n' "$status" "$1" "$(date -u +%FT%TZ)" >"$src/cloud_runs/shutdown.json.tmp"
mv "$src/cloud_runs/shutdown.json.tmp" "$src/cloud_runs/shutdown.json"
sync
systemctl --no-block poweroff
