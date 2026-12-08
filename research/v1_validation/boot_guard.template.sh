#!/usr/bin/env bash
set -eu

# Deadline and startup cutoff are filled on the operator machine before boot.
deadline=GRAPHCR_DEADLINE_PLACEHOLDER
install_cutoff=GRAPHCR_INSTALL_CUTOFF_PLACEHOLDER
for unit in graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service \
    graphcr-deadline-finalize.timer graphcr-cpal.service graphcr-cpal-finalize.service \
    graphcr-cpal-deadline.timer graphcr-cpal-boot-watchdog.timer graphcr-cpal-boot-watchdog.service \
    graphcr-classifiers.service graphcr-classifiers-finalize.service graphcr-classifiers-deadline.timer \
    graphcr-v2.service graphcr-v2-finalize.service graphcr-v2-deadline.timer; do
    systemctl stop "$unit" 2>/dev/null || true
    systemctl disable "$unit" 2>/dev/null || true
    install -d "/etc/systemd/system/$unit.d"
    printf '[Unit]\nConditionPathExists=!/var/lib/graphcr-v1-validation-active\n' >"/etc/systemd/system/$unit.d/v1-validation-boot-guard.conf"
done
touch /var/lib/graphcr-v1-validation-active

# Keep the failsafe separate from the scheduler, audit and original services.
cat >/etc/systemd/system/graphcr-v1-budget-failsafe.service <<'UNIT'
[Unit]
Description=GraphCR V1 irreversible compute deadline
[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl --no-block poweroff
UNIT
calendar=$(date -u -d "@$deadline" '+%Y-%m-%d %H:%M:%S UTC')
cat >/etc/systemd/system/graphcr-v1-budget-failsafe.timer <<UNIT
[Unit]
Description=Enforce the authorized GraphCR V1 compute deadline
[Timer]
OnCalendar=$calendar
Persistent=true
AccuracySec=1s
Unit=graphcr-v1-budget-failsafe.service
[Install]
WantedBy=timers.target
UNIT

cat >/etc/systemd/system/graphcr-v1-install-watchdog.service <<'UNIT'
[Unit]
Description=Power off if the researcher never installed a live campaign
[Service]
Type=oneshot
ExecCondition=/bin/sh -c '! /usr/bin/systemctl is-active --quiet graphcr-v1-validation.service'
ExecStart=/usr/bin/systemctl --no-block poweroff
UNIT
calendar=$(date -u -d "@$install_cutoff" '+%Y-%m-%d %H:%M:%S UTC')
cat >/etc/systemd/system/graphcr-v1-install-watchdog.timer <<UNIT
[Timer]
OnCalendar=$calendar
AccuracySec=1s
Persistent=true
Unit=graphcr-v1-install-watchdog.service
UNIT
systemctl daemon-reload
systemctl enable --now graphcr-v1-budget-failsafe.timer
systemctl start graphcr-v1-install-watchdog.timer