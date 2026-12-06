#!/usr/bin/env bash
# Phase 80: push one flat lib set to the device. The set must hold the four
# libs and may hold a sha256.txt; this script writes a fresh manifest.
#   p80_push.sh <flat-lib-dir> <device-set-name>
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
SRC=${1:?source dir}
SET=${2:?set name}
L=/data/local/tmp/c46-27b/libs
D=$L/$SET

for f in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so; do
    [ -f "$SRC/$f" ] || { echo "P80P REFUSING missing $SRC/$f"; exit 2; }
done

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device
adb shell "mkdir -p $D" || exit 2
for f in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so; do
    adb push "$(cygpath -w "$SRC/$f")" "$D/$f" >/dev/null || { echo "P80P PUSH_FAIL $f"; exit 2; }
done
adb shell "cd $D && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so > sha256.txt && cat sha256.txt"
echo "P80P_OK set $SET"
