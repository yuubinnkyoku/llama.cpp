#!/usr/bin/env bash
# Phase 89: gate status + adb connectivity + device inventory.
# Wrap with: bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_probe.sh
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "=== gate status (before) ==="
bash /d/npu-gate/gate.sh status

echo "=== adb start-server ==="
adb start-server 2>&1 | tail -2
adb devices -l 2>&1 | tr -d '\r'

if ! adb devices | awk 'NR>1 && $2=="device"{f=1} END{exit !f}'; then
    echo "=== no device, try tcp ==="
    for s in 192.168.55.15:5555; do
        adb connect "$s" 2>&1 | tail -1
    done
    sleep 3
    adb devices -l 2>&1 | tr -d '\r'
fi

SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
if [ -z "${SER:-}" ]; then
    echo "P89PROBE NO_DEVICE"
    echo "=== net check ==="
    ipconfig 2>/dev/null | grep -E "IPv4|192\.168" | head -8
    exit 3
fi
echo "P89PROBE serial $SER"
export ANDROID_SERIAL="$SER"

echo "=== device inventory ==="
adb shell "mkdir -p $D"
adb push "$(cygpath -w "$HERE/p89_info.sh")" "$D/p89_info.sh" >/dev/null 2>&1
adb shell "sh $D/p89_info.sh" 2>&1 | tr -d '\r'

echo "=== gate status (after) ==="
bash /d/npu-gate/gate.sh status
echo "P89PROBE_DONE"
