#!/bin/bash
set -eu
for n in graphcr-classifiers.service graphcr-classifiers-finalize.service graphcr-classifiers-deadline.timer graphcr-cpal.service graphcr-cpal-finalize.service graphcr-cpal-deadline.timer graphcr-cpal-boot-watchdog.service graphcr-cpal-boot-watchdog.timer graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service graphcr-deadline-finalize.timer graphcr-v2.service graphcr-v2-deadline.timer; do
    d="/run/systemd/system/$n.d"
    install -d "$d"
    printf '[Unit]\nConditionPathExists=/run/graphcr-allow-campaign-on-retrieval\n' > "$d/retrieval-only.conf"
done
systemctl daemon-reload
for n in graphcr-classifiers-deadline.timer graphcr-cpal-deadline.timer graphcr-cpal-boot-watchdog.timer graphcr-deadline-finalize.timer graphcr-v2-deadline.timer; do
    if systemctl is-active --quiet "$n"; then systemctl stop "$n"; fi
done
touch /run/graphcr-classifier-retrieval-ready
