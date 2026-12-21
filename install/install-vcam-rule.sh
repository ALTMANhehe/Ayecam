#!/usr/bin/env bash
# Make Discord/Electron see Ayecam's /dev/video10 virtual camera.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RULE_SRC="$HERE/99-ayecam-vcam.rules"
RULE_DST="/etc/udev/rules.d/99-ayecam-vcam.rules"

if [ ! -e /dev/video10 ]; then
    echo "ERROR: /dev/video10 does not exist. Load v4l2loopback first." >&2
    exit 1
fi

sudo install -m 0644 "$RULE_SRC" "$RULE_DST"
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change /sys/class/video4linux/video10

echo "Installed $RULE_DST"
echo "udev now reports:"
udevadm info /dev/video10 | grep -E 'ID_V4L_PRODUCT|ID_V4L_CAPABILITIES'
echo
echo "Next: start Ayecam, press Start, then fully quit and reopen Discord."
