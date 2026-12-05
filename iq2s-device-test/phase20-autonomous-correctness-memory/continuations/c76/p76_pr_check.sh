#!/usr/bin/env bash
# Phase 76: validate the PR branch build (IQ2_XS only) on the device.
#   p76_pr_check.sh <build-dir> <device-set>
# Pushes the set, runs test-backend-ops for iq2_xs and iq2_xxs, then runs the 27B
# twice to show the run order effect on splits.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD=${1:?build dir}
SET=${2:-pr76}
L=/data/local/tmp/c46-27b/libs/$SET
B=/data/local/tmp/c46-27b

bash "$HERE/../c75/p75_push.sh" "$BUILD" "$SET" || { echo "P76P PUSH_FAIL"; exit 2; }

for T in iq2_xs iq2_xxs; do
    adb shell "cd $B && LD_LIBRARY_PATH=$L ADSP_LIBRARY_PATH=$L GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p $T --output console" > "$B/pr76_tbo_$T.log" 2>&1
    RC=$?
    echo "P76P TBO $T rc=$RC cases=$(grep -cE '^\s+MUL_MAT' "$B/pr76_tbo_$T.log") fail=$(grep -c 'FAIL' "$B/pr76_tbo_$T.log")"
done

EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76P EVID_FAIL"; exit 2; }

echo "P76P == run a (first in session) =="
adb shell "sh $B/p76_evid.sh c76p_a 44 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY"
echo "P76P == run b (second in session) =="
adb shell "NO_LOGITS=0 sh $B/p76_evid.sh c76p_b 44 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_OUT|P75E_RESTORED|P75E_STRAY"
echo "P76P done"
