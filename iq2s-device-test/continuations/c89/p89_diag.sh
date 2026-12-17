#!/usr/bin/env bash
# Phase 89: connection diagnostics. Run through the gate.
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}

echo "=== adb version ==="
adb version 2>&1 | head -2
echo "=== start server ==="
adb start-server 2>&1 | tail -2
echo "=== connect $SERIAL ==="
adb connect "$SERIAL" 2>&1 | tail -2
sleep 3
echo "=== devices ==="
adb devices -l 2>&1 | tr -d '\r'
echo "=== serial state ==="
adb -s "$SERIAL" get-state 2>&1 | tr -d '\r'
echo "=== usb serial state ==="
adb -s 324753221196 get-state 2>&1 | tr -d '\r'
echo "=== net ==="
ipconfig 2>/dev/null | grep -A3 -i "192.168.55" | head -12
echo "P89D_DONE"
