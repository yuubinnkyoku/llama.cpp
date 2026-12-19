#!/usr/bin/env bash
# Phase 89: connection diagnostics. Run through the gate.
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
echo "=== adb version ==="
adb version 2>&1 | head -2
echo "=== start server ==="
adb start-server 2>&1 | tail -2
echo "=== devices ==="
adb devices -l 2>&1 | tr -d '\r'
. "$(cd "$(dirname "$0")" && pwd)/p91_common.sh"
require_serial P89D
echo "=== serial state ==="
adb -s "$ANDROID_SERIAL" get-state 2>&1 | tr -d '\r'
echo "=== net ==="
ipconfig 2>/dev/null | grep -A3 -i "192.168.55" | head -12
echo "P89D_DONE"
