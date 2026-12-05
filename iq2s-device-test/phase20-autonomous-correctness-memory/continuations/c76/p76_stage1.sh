#!/usr/bin/env bash
# Phase 76 stage 1: push the rebased IQ2_XS lib set, run the IQ2 test-backend-ops
# rows and one 27B evidence run, then prove the standard set is back.
# Host side. Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p76_stage1.sh
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}

HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD=${BUILD:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c76/build/c76}
SET=${SET:-up76}
TAG=${TAG:-c76base}
NGL=${NGL:-44}
NT=${NT:-128}
B=/data/local/tmp/c46-27b
L=$B/libs

echo "P76S1 start set $SET tag $TAG ngl $NGL nt $NT build $BUILD"
adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device

bash "$HERE/../c75/p75_push.sh" "$BUILD" "$SET" || { echo "P76S1 PUSH_FAIL"; exit 2; }
adb shell "cat $L/$SET/sha256.txt" | sed 's/^/P76S1_MANIFEST /'

tbo() {  # $1 pattern
    adb shell "cd $B && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p $1 --output console" 2>&1 | tee /tmp/p76_tbo_$1.log
    echo "P76S1_TBO $1 rc ${PIPESTATUS[0]} cases $(grep -cE '^\s+MUL_MAT' /tmp/p76_tbo_$1.log) fail $(grep -c FAIL /tmp/p76_tbo_$1.log)"
}

if [ "${SKIP_TBO:-0}" != "1" ]; then
    tbo iq2_xs
    tbo iq2_xxs
fi

# device side evidence script, converted to LF (a CRLF copy dies on 'set: -: unknown option')
EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76S1 EVID_PUSH_FAIL"; exit 2; }
adb shell "sh $B/p76_evid.sh $TAG $NGL $NT $SET" 2>&1 | tee "$HERE/p76_evid_$TAG.log"

echo "P76S1 gate status snapshot requested after this run"
