#!/bin/bash
# Phase 85: one gate session for the three device items.
#   1) raw test-backend-ops logs left by Phase 84 (/data/local/tmp/c84/tbo_*.txt)
#   2) a header-only copy of the 27B GGUF, for the byte census by type
#   3) layer fusion count: vanilla master u84 and branch r84, verbose 1
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p85_session.sh
set -u
export MSYS_NO_PATHCONV=1
SER=192.168.55.15:5555
ADB="adb -s $SER"
H="$(cd "$(dirname "$0")" && pwd)"
OUT=$H/logs
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
A=D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84/build/r84
U=D:/ghq/github.com/yuubinnkyoku/llama.cpp-u84/build/u84
D=/data/local/tmp/c84

mkdir -p "$OUT"

echo "=== preflight ==="
adb connect "$SER" >/dev/null 2>&1
STATE=""
for _ in $(seq 1 20); do
    STATE=$($ADB get-state 2>/dev/null | tr -d '\r')
    [ "$STATE" = device ] && break
    sleep 3
done
adb devices | tr -d '\r'
if [ "$STATE" != device ]; then
    echo "S85 NO_DEVICE state=$STATE"
    exit 90
fi
$ADB shell "getprop ro.product.model; uptime" | tr -d '\r'
echo "=== orphans before ==="
$ADB shell "ps -A -o PID,NAME | grep -iE 'decode-probe|llama|probe|test-backend' | grep -v grep" | tr -d '\r' || echo "orphans=none"

PRE=$($ADB shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')
echo "=== stock libs before ==="
echo "$PRE"

echo "=== item 1: Phase 84 tbo raw logs ==="
$ADB shell "ls -l $D/tbo_*.txt 2>/dev/null" | tr -d '\r'
for t in iq2_xs iq2_s iq3_xxs iq3_s iq2_xxs iq4_xs; do
    echo "--- tbo_$t"
    $ADB shell "grep -E 'tests passed|backends passed|Backend.*[0-9]+/[0-9]+' $D/tbo_$t.txt 2>/dev/null | head -6" | tr -d '\r'
    $ADB shell "grep -cE '^  [A-Za-z0-9]+: OK' $D/tbo_$t.txt 2>/dev/null | head -1" | tr -d '\r'
done

echo "=== item 2: GGUF header copy ==="
$ADB exec-out "head -c 12582912 $MODEL" > "$OUT/model_header.bin"
echo "S85 header bytes $(stat -c %s "$OUT/model_header.bin")"
$ADB shell "stat -c '%s %Y' $MODEL" | tr -d '\r'

echo "=== item 3a: vanilla master, fusion on, verbose 1 ==="
OUT=$OUT BUILD=$U V=1 GGML_HEXAGON_OPFUSION=1 bash "$H/../c84/p84_run.sh" up84b c85uNX 44 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_HTENS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E FAIL|P84E REFUSING|P84R done|P84R pulled|P84R NO_DEVICE"
RU=$(grep -oE "dir /data/local/tmp/c46-27b/runs/[^ ]*" "$OUT/p84_evid_c85uNX.log" | tail -1 | awk '{print $2}')
echo "S85 run dir u $RU"

echo "=== item 3b: branch, fusion on, verbose 1 ==="
OUT=$OUT BUILD=$A V=1 GGML_HEXAGON_OPFUSION=1 bash "$H/../c84/p84_run.sh" up84a c85aNX 44 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_HTENS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E FAIL|P84E REFUSING|P84R done|P84R pulled|P84R NO_DEVICE"
RA=$(grep -oE "dir /data/local/tmp/c46-27b/runs/[^ ]*" "$OUT/p84_evid_c85aNX.log" | tail -1 | awk '{print $2}')
echo "S85 run dir a $RA"

echo "=== item 3c: extract op lines ==="
for spec in "u:$RU" "a:$RA"; do
    tag=${spec%%:*}
    R=${spec#*:}
    [ -n "$R" ] || { echo "S85 extract skip $tag (no dir)"; continue; }
    $ADB shell "grep -F 'execute-op MUL_MAT' $R/stderr.txt > $D/c85_${tag}_exec.txt 2>/dev/null; grep -E 'supports-op MUL_MAT.*ffn_(gate|up)\.weight' $R/stderr.txt > $D/c85_${tag}_supp.txt 2>/dev/null; wc -l $D/c85_${tag}_exec.txt $D/c85_${tag}_supp.txt; ls -l $R/stderr.txt" | tr -d '\r'
    for f in exec supp; do
        $ADB pull "$D/c85_${tag}_${f}.txt" "$(cygpath -w "$OUT/c85_${tag}_${f}.txt")" 2>/dev/null | tail -1
    done
done

echo "=== cleanup checks ==="
POST=$($ADB shell "cd /data/local/tmp/c46-27b/libs && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so" | tr -d '\r')
echo "=== stock libs after ==="
echo "$POST"
if [ "$PRE" = "$POST" ]; then echo "S85_STOCK matched"; else echo "S85_STOCK changed"; fi
echo "=== orphans after ==="
$ADB shell "ps -A -o PID,NAME | grep -iE 'decode-probe|llama|probe|test-backend' | grep -v grep" | tr -d '\r' || echo "orphans=none"
echo "=== S85 DONE ==="
bash /d/npu-gate/gate.sh status
