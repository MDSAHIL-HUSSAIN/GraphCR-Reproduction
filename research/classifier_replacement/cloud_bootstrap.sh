#!/bin/bash
set -eu
for unit in graphcr-cpal.service graphcr-cpal-finalize.service graphcr-cpal-deadline.timer graphcr-v2.service graphcr-v2-deadline.timer; do
    install -d "/run/systemd/system/$unit.d"
    printf '[Unit]\nConditionPathExists=/run/graphcr-allow-archived-campaign\n' > "/run/systemd/system/$unit.d/classifier-guard.conf"
done
systemctl daemon-reload
systemctl stop graphcr-cpal-deadline.timer graphcr-v2-deadline.timer || true
#!/bin/bash
set -eu
install -d /var/lib
touch /var/lib/graphcr-cpal-active
for unit in graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service; do
    install -d "/etc/systemd/system/$unit.d"
    printf '[Unit]\nConditionPathExists=!/var/lib/graphcr-cpal-active\n' > "/etc/systemd/system/$unit.d/cpal-boot-guard.conf"
done
systemctl daemon-reload
systemctl stop graphcr-finalize.service graphcr-paper-followup.service graphcr-cloud.service || true
systemctl disable graphcr-cloud.service graphcr-paper-followup.service graphcr-finalize.service || true
systemctl disable --now graphcr-deadline-finalize.timer
systemctl disable --now graphcr-v2-deadline.timer 2>/dev/null || true
calendar=$(date -u -d "@1796804550" '+%Y-%m-%d %H:%M:%S UTC')
cat >/etc/systemd/system/graphcr-cpal-boot-watchdog.service <<'EOF'
[Unit]
Description=Power off CPAL VM if it reaches the compute deadline
[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl --no-block poweroff
EOF
cat >/etc/systemd/system/graphcr-cpal-boot-watchdog.timer <<EOF
[Unit]
Description=CPAL cloud budget failsafe
[Timer]
OnCalendar=$calendar
AccuracySec=1s
Persistent=true
Unit=graphcr-cpal-boot-watchdog.service
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now graphcr-cpal-boot-watchdog.timer
