#!/usr/bin/env bash
# Phase 76: A/B/A on splits. Same script, same model, three runs in one session:
#   A  pr76  (IQ2_XS tiled)
#   B  up75b (plain upstream master 7f6ead10de)
#   A  pr76  again
# The point is to see whether splits follows the lib set or the run position.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/data/local/tmp/c46-27b

EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76A EVID_FAIL"; exit 2; }

for STEP in "a1 pr76" "b up75b" "a2 pr76"; do
    set -- $STEP
    echo "P76A == $1 set $2 =="
    adb shell "sh $B/p76_evid.sh c76aba_$1 44 128 $2" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY"
done
echo "P76A done"
