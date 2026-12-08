#!/bin/bash
set -uo pipefail
root=/home/sahil/GraphCR-Reproduction
base=$root/research/active_acquisition
out=$base/cloud_runs
deadline=$1
systemctl stop graphcr-cpal.service
cd "$root" || exit 1
runuser -u sahil -- .venv-cloud/bin/python -B "$base/final_audit.py" "$base/cloud_reference" "$out" >"$out/final_audit.log" 2>&1
status=$?
printf '{"audit_exit":%s,"deadline_epoch":%s,"shutdown_requested_utc":"%s"}\n' \
    "$status" "$deadline" "$(date -u +%FT%TZ)" >"$out/shutdown.json.tmp"
mv "$out/shutdown.json.tmp" "$out/shutdown.json"
sync
systemctl --no-block poweroff

