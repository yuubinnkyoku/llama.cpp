#!/usr/bin/env bash
# Phase 84 goal 3: one gate session for the 27B A/B/A.
# Preflight (adb state, model, runner), stock lib snapshot before and after,
# then CPU reference, A1, B, A2 through p84_27b.sh.
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p84_session2.sh
set -u
export MSYS_NO_PATHCONV=1
SER=192.168.55.15:5555
H="$(cd "$(dirname "$0")" && pwd)"
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf

adb connect "$SER" >/dev/null 2>&1
STATE=""
for _ in $(seq 1 20); do
    STATE=$(adb -s "$SER" get-state 2>/dev/null | tr -d '\r')
    [ "$STATE" = device ] && break
    sleep 3
done
adb devices | tr -d '\r'
if [ "$STATE" != device ]; then
    echo "S2 NO_DEVICE state=$STATE"
    exit 90
fi

echo "=== prerequisites ==="
adb -s "$SER" shell "ls -l /data/local/tmp/c46-27b/p53_run.sh; stat -c %s $MODEL; uptime" 2>&1 | tr -d '\r'
PRE=$(adb -s "$SER" shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')
echo "=== stock libs before ==="
echo "$PRE"

bash "$H/p84_27b.sh"

echo "=== stock libs after ==="
POST=$(adb -s "$SER" shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')
echo "$POST"
if [ "$PRE" = "$POST" ]; then
    echo "S2_STOCK matched"
else
    echo "S2_STOCK changed"
fi
echo "=== orphans after ==="
adb -s "$SER" shell "ps -A -o PID,NAME | grep -iE 'decode-probe|llama' | grep -v grep" | tr -d '\r' || echo "orphans=none"
echo "=== S2 DONE ==="
