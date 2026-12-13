#!/bin/bash
# Phase 85: attribute the plain-master wrong-token result to a fusion class.
# GGML_HEXAGON_OPFUSION is a bitmask when > 1, so two runs split the set:
#   c85nx16 : MUL_MAT_NX only (16)
#   c85nxno : every fusion except MUL_MAT_NX (2097150 - 16)
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p85_fuse.sh
set -u
export MSYS_NO_PATHCONV=1
SER=192.168.55.15:5555
ADB="adb -s $SER"
H="$(cd "$(dirname "$0")" && pwd)"
OUT=$H/logs
U=D:/ghq/github.com/yuubinnkyoku/llama.cpp-u84/build/u84

echo "=== preflight ==="
adb connect "$SER" >/dev/null 2>&1
STATE=""
for _ in $(seq 1 20); do
    STATE=$($ADB get-state 2>/dev/null | tr -d '\r')
    [ "$STATE" = device ] && break
    sleep 3
done
if [ "$STATE" != device ]; then
    echo "S85F NO_DEVICE state=$STATE"
    exit 90
fi
$ADB shell "uptime" | tr -d '\r'
PRE=$($ADB shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')

echo "=== nx only (mask 16) ==="
OUT=$OUT BUILD=$U GGML_HEXAGON_OPFUSION=16 bash "$H/../c84/p84_run.sh" up84b c85nx16 44 128 2>&1 | grep -E "P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E FAIL|P84R done|P84R NO_DEVICE"

echo "=== every fusion except nx (mask 2097134) ==="
OUT=$OUT BUILD=$U GGML_HEXAGON_OPFUSION=2097134 bash "$H/../c84/p84_run.sh" up84b c85nxno 44 128 2>&1 | grep -E "P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E FAIL|P84R done|P84R NO_DEVICE"

POST=$($ADB shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')
if [ "$PRE" = "$POST" ]; then echo "S85F_STOCK matched"; else echo "S85F_STOCK changed"; fi
$ADB shell "ps -A -o PID,NAME | grep -iE 'decode-probe|llama' | grep -v grep" | tr -d '\r' || echo "orphans=none"
echo "=== S85F DONE ==="
bash /d/npu-gate/gate.sh status
