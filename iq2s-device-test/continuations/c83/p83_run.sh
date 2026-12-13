#!/usr/bin/env bash
# Phase 83: run one 27B pass on the device with a given lib set, then pull the logs.
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p83_run.sh ...
#
#   p83_run.sh <set> <tag> <ngl> <prompt-tokens>
#
# BUILD must point at the host build dir of the set being run.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD=${BUILD:?build dir required}
B=/data/local/tmp/c46-27b
SET=${1:?set name}
TAG=${2:?tag}
NGL=${3:-44}
NT=${4:-128}
OUT=${OUT:-$HERE/logs}
mkdir -p "$OUT"

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
for _ in $(seq 1 20); do
    [ "$(adb devices | awk -v s="$ANDROID_SERIAL" '$1==s{print $2}')" = "device" ] && break
    sleep 1
done
[ "$(adb devices | awk -v s="$ANDROID_SERIAL" '$1==s{print $2}')" = "device" ] || { echo "P83R NO_DEVICE"; exit 3; }

bash "$HERE/p83_push.sh" "$BUILD" "$SET" || { echo "P83R PUSH_FAIL"; exit 2; }
tr -d '\r' < "$HERE/p83_evid.sh" > "$HERE/p83_evid_lf.sh"
adb push "$(cygpath -w "$HERE/p83_evid_lf.sh")" "$B/p83_evid.sh" >/dev/null || { echo "P83R EVID_PUSH_FAIL"; exit 2; }

adb logcat -c >/dev/null 2>&1
ENVP=""
for v in P77_TILED_OFF V P77_OPFILTER P77_MBUF P77_VTCM NO_LOGITS; do
    eval "val=\${$v:-}"
    if [ -n "$val" ]; then
        ENVP="$ENVP $v=$val"
    fi
done
echo "P83R env$ENVP"
adb shell "$ENVP sh $B/p83_evid.sh $TAG $NGL $NT $SET" 2>&1 | tee "$OUT/p83_evid_$TAG.log"
RC=${PIPESTATUS[0]}
adb logcat -d -t 800 2>/dev/null | grep -iE "adsprpc|fastrpc|subsys|hexagon|dsp|rpc" > "$OUT/p83_logcat_$TAG.log" || true

RD=$(grep -oE "dir /data/local/tmp/c46-27b/runs/[^ ]*" "$OUT/p83_evid_$TAG.log" | tail -1 | awk '{print $2}')
if [ -n "$RD" ]; then
    mkdir -p "$OUT/$TAG"
    for f in stderr.txt stdout.txt exit.txt; do
        adb pull "$RD/$f" "$(cygpath -w "$OUT/$TAG/$f")" >/dev/null 2>&1 || echo "P83R PULL_FAIL $f"
    done
    echo "P83R pulled $RD -> $OUT/$TAG"
    echo "P83R splits $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/$TAG/stderr.txt" 2>/dev/null | tail -1)"
    echo "P83R lastops $(grep -E 'execute-op' "$OUT/$TAG/stderr.txt" 2>/dev/null | tail -4 | tr '\n' '|')"
    echo "P83R tail $(tail -6 "$OUT/$TAG/stderr.txt" 2>/dev/null | tr '\n' '|')"
fi
echo "P83R done $TAG rc $RC"
