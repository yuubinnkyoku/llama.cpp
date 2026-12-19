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

. "$HERE/p91_common.sh"
require_serial P89PROBE
echo "P89PROBE serial $ANDROID_SERIAL"

echo "=== device inventory ==="
adb shell "mkdir -p $D"
adb push "$(cygpath -w "$HERE/p89_info.sh")" "$D/p89_info.sh" >/dev/null 2>&1
adb shell "sh $D/p89_info.sh" 2>&1 | tr -d '\r'

echo "=== gate status (after) ==="
bash /d/npu-gate/gate.sh status
echo "P89PROBE_DONE"
