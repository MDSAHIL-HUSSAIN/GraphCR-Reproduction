#!/bin/bash
set -eu
for unit in graphcr-cpal.service graphcr-cpal-finalize.service graphcr-cpal-deadline.timer graphcr-cpal-boot-watchdog.service graphcr-cpal-boot-watchdog.timer graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service graphcr-deadline-finalize.timer graphcr-v2.service graphcr-v2-deadline.timer; do
    dir="/run/systemd/system/$unit.d"
    install -d "$dir"
    printf '[Unit]\nConditionPathExists=/run/graphcr-allow-campaign-on-retrieval\n' > "$dir/retrieval-only.conf"
done
systemctl daemon-reload
systemctl stop graphcr-cpal-deadline.timer graphcr-cpal-boot-watchdog.timer graphcr-deadline-finalize.timer graphcr-v2-deadline.timer
touch /run/graphcr-retrieval-ready
