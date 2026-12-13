#!/usr/bin/env bash
# Phase 84: push one lib set to the device and record its manifest.
#   p83_push.sh <build-dir> <device-set-name>
# Build dir is a Windows style path because MSYS_NO_PATHCONV is set.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
BUILD=${1:?build dir}
SET=${2:?set name}
L=/data/local/tmp/c46-27b/libs
D=$L/$SET

adb shell "mkdir -p $D" || exit 2
adb push "$BUILD/bin/libggml-base.so"    "$D/libggml-base.so"    >/dev/null || exit 2
adb push "$BUILD/bin/libggml-cpu.so"     "$D/libggml-cpu.so"     >/dev/null || exit 2
adb push "$BUILD/bin/libggml-hexagon.so" "$D/libggml-hexagon.so" >/dev/null || exit 2
adb push "$BUILD/ggml/src/ggml-hexagon/libggml-htp-v81.so" "$D/libggml-htp-v81.so" >/dev/null || exit 2
LIBGGML=""
if [ -f "$BUILD/bin/libggml.so" ]; then
    adb push "$BUILD/bin/libggml.so" "$D/libggml.so" >/dev/null || exit 2
    LIBGGML="libggml.so"
fi
adb shell "cd $D && sha256sum libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so $LIBGGML > sha256.txt && cat sha256.txt"
echo "PUSH_OK set $SET"
