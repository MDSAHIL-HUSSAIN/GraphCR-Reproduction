#!/bin/bash
set -uo pipefail
root=/home/sahil/GraphCR-Reproduction
systemctl stop graphcr-v2.service
cd "$root" || exit 1
runuser -u sahil -- .venv-cloud/bin/python -B research/v2/final_report.py \
    > research/v2/development/finalization.log 2>&1
status=$?
printf '{"report_exit":%s,"shutdown_requested_utc":"%s"}\n' \
    "$status" "$(date -u +%FT%TZ)" > research/v2/development/shutdown.json.tmp
mv research/v2/development/shutdown.json.tmp research/v2/development/shutdown.json
sync
systemctl --no-block poweroff

