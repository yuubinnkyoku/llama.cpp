#!/usr/bin/env bash
# Phase 76: 27B measurement with the three new types. Swap in the up76 set once,
# run a warm-up pass, the measured pass with logits, and a CPU-only pass, then
# restore the standard set and prove it.
#
# The device gives splits 246 or 262 for the same binaries depending on how warm
# the device is, so the first pass is a warm-up and the second is the data point.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/data/local/tmp/c46-27b
SET=${SET:-up76}

EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76M PUSH_FAIL"; exit 2; }

echo "P76M == warm-up (no logits) =="
adb shell "sh $B/p76_evid.sh c76_4t_warm 44 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY|P75E_DONE"

echo "P76M == measured (logits on) =="
adb shell "NO_LOGITS=0 sh $B/p76_evid.sh c76_4t 44 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_OUT|P75E_RESTORED|P75E_STRAY|P75E_DONE"

echo "P76M == cpu only reference (logits on) =="
adb shell "NO_LOGITS=0 sh $B/p76_evid.sh c76_cpu 0 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_OUT|P75E_RESTORED|P75E_STRAY|P75E_DONE"
echo "P76M done"
