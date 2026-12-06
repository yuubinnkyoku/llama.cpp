#!/usr/bin/env bash
# Phase 79: push a lib set and run one 27B pass on the device, then pull the run
# logs to the host tree. Wrap with the NPU gate.
#
#   p79_run.sh <set> <tag> [ngl] [prompt-tokens]
#
# Environment passed through to the device run: P77_TILED_OFF, V, P77_OPFILTER,
# P77_MBUF, P77_VTCM, NO_LOGITS.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c79}
BUILD=${BUILD:-$REPO/build/c79}
B=/data/local/tmp/c46-27b
SET=${1:?set name}
TAG=${2:?tag}
NGL=${3:-44}
NT=${4:-128}
OUT=${OUT:-$HERE/logs}
mkdir -p "$OUT"

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device

bash "$HERE/p78_push.sh" "$BUILD" "$SET" || { echo "P77R PUSH_FAIL"; exit 2; }
tr -d '\r' < "$HERE/p79_evid.sh" > "$HERE/p79_evid_lf.sh"
adb push "$(cygpath -w "$HERE/p79_evid_lf.sh")" "$B/p79_evid.sh" >/dev/null || { echo "P77R EVID_PUSH_FAIL"; exit 2; }

adb logcat -c >/dev/null 2>&1
ENVP=""
for v in P77_TILED_OFF V P77_OPFILTER P77_MBUF P77_VTCM NO_LOGITS; do
    eval "val=\${$v:-}"
    if [ -n "$val" ]; then
        ENVP="$ENVP $v=$val"
    fi
done
echo "P77R env$ENVP"
adb shell "$ENVP sh $B/p79_evid.sh $TAG $NGL $NT $SET" 2>&1 | tee "$OUT/p79_evid_$TAG.log"
RC=${PIPESTATUS[0]}
adb logcat -d -t 800 2>/dev/null | grep -iE "adsprpc|fastrpc|subsys|hexagon|dsp|rpc" > "$OUT/p78_logcat_$TAG.log" || true

RD=$(grep -oE "dir /data/local/tmp/c46-27b/runs/[^ ]*" "$OUT/p79_evid_$TAG.log" | tail -1 | awk '{print $2}')
if [ -n "$RD" ]; then
    mkdir -p "$OUT/$TAG"
    for f in stderr.txt stdout.txt exit.txt; do
        adb pull "$RD/$f" "$(cygpath -w "$OUT/$TAG/$f")" >/dev/null 2>&1 || echo "P77R PULL_FAIL $f"
    done
    echo "P77R pulled $RD -> $OUT/$TAG"
    echo "P77R splits $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/$TAG/stderr.txt" 2>/dev/null | tail -1)"
    echo "P77R lastops $(grep -E 'execute-op' "$OUT/$TAG/stderr.txt" 2>/dev/null | tail -4 | tr '\n' '|')"
    echo "P77R tail $(tail -6 "$OUT/$TAG/stderr.txt" 2>/dev/null | tr '\n' '|')"
fi
echo "P77R done $TAG rc $RC"
