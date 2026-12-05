#!/usr/bin/env bash
# Phase 76: push the current lib set and run one 27B pass with it.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/data/local/tmp/c46-27b
SET=${SET:-up76}
TAG=${TAG:-c76_one}
bash "$HERE/../c75/p75_push.sh" "D:/ghq/github.com/yuubinnkyoku/llama.cpp-c76/build/c76" "$SET" >/dev/null || { echo "P76O PUSH_FAIL"; exit 2; }
EV="$HERE/p76_evid_lf.sh"
tr -d '\r' < "$HERE/../c75/p75_evid.sh" > "$EV"
adb push "$(cygpath -w "$EV")" $B/p76_evid.sh >/dev/null || { echo "P76O EVID_FAIL"; exit 2; }
adb shell "sh $B/p76_evid.sh $TAG 44 128 $SET" 2>&1 | grep -E "P75E_RUN|P75E_SPLITS|P75E_RESTORED|P75E_STRAY|P75E_OUT"
echo "P76O done $TAG"
