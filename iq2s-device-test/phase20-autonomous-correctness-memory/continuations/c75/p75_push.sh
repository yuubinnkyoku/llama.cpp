#!/usr/bin/env bash
# Phase 75 push a lib set and the test binary to the device.
#   p75_push.sh <build-dir> <device-set-name>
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

# test binary in its own directory, libs resolved from the set dir
if [ -f "$BUILD/bin/test-backend-ops" ]; then
    adb shell "mkdir -p /data/local/tmp/c46-27b/tbo75" || exit 2
    adb push "$BUILD/bin/test-backend-ops" "/data/local/tmp/c46-27b/tbo75/test-backend-ops" >/dev/null || exit 2
    adb shell "chmod 755 /data/local/tmp/c46-27b/tbo75/test-backend-ops"
fi
echo "PUSH_OK set $SET"
