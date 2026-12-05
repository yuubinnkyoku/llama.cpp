#!/usr/bin/env bash
# Phase 76: build the IQ2_S identity probe for Android, push the current lib set
# and run the probe plus the IQ2_S test-backend-ops rows on the device.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c76
BUILD=${BUILD:-$REPO/build/c76}
SET=${SET:-up76}
B=/data/local/tmp/c46-27b
L=$B/libs
NDK=D:/android-sdk/ndk/29.0.14206865
CXX=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android28-clang++

cd "$REPO" || exit 2
"$CXX" -O2 -std=c++17 -I ggml/include -I ggml/src -I . \
    "$(cygpath -w "$HERE/p76_iq2s_matrix.cpp")" -o "$(cygpath -w "$HERE/p76_iq2s_matrix")" \
    -L "$BUILD/bin" -lggml -lggml-base -Wl,-rpath,$L/$SET || { echo "PROBE_COMPILE_FAIL"; exit 2; }
echo "P76P COMPILE_OK $(stat -c%s "$HERE/p76_iq2s_matrix") B"

bash "$HERE/../c75/p75_push.sh" "$BUILD" "$SET" || { echo "P76P PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p76_iq2s_matrix")" "$L/$SET/p76_iq2s_matrix" >/dev/null || { echo "P76P PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p76_iq2s_matrix"

adb shell "cd $L/$SET && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./p76_iq2s_matrix" 2>&1 | tail -40
echo "P76P_PROBE_RC=$?"

adb shell "cd $B && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p iq2_s --output console" 2>&1 | tee "$HERE/p76_tbo_iq2s.log" | tail -6
echo "P76P_TBO iq2_s cases $(grep -cE '^\s+MUL_MAT' "$HERE/p76_tbo_iq2s.log") fail $(grep -c FAIL "$HERE/p76_tbo_iq2s.log")"
echo "P76P done"
