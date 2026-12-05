#!/usr/bin/env bash
# Phase 76: run the same 27B pass with the Phase 75 lib set and with the rebased
# set back to back, to tell a code difference from a device state difference.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/data/local/tmp/c46-27b

EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76AB PUSH_FAIL"; exit 2; }

adb shell "sh $B/p76_evid.sh c76_old 44 128 up75" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY"
adb shell "sh $B/p76_evid.sh c76_new 44 128 up76" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY"
echo "P76AB done"
