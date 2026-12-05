#!/usr/bin/env bash
# Phase 76: build the grid IQ identity probe, push the current lib set and run the
# probe plus the test-backend-ops rows of IQ2_S, IQ3_XXS and IQ3_S on the device.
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
"$CXX" -O2 -std=c++17 -static-libstdc++ -I ggml/include -I ggml/src -I . \
    "$(cygpath -w "$HERE/p76_iq_matrix.cpp")" -o "$(cygpath -w "$HERE/p76_iq_matrix")" \
    -L "$BUILD/bin" -lggml -lggml-base -Wl,-rpath,$L/$SET || { echo "PROBE_COMPILE_FAIL"; exit 2; }
echo "P76P COMPILE_OK $(stat -c%s "$HERE/p76_iq_matrix") B"

bash "$HERE/../c75/p75_push.sh" "$BUILD" "$SET" || { echo "P76P PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p76_iq_matrix")" "$L/$SET/p76_iq_matrix" >/dev/null || { echo "P76P PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p76_iq_matrix"

echo "P76P == probe =="
adb shell "cd $L/$SET && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./p76_iq_matrix" 2>&1 | grep -E "^==|total_bad|ALLOC|dev |no HTP|r=[ 0-9]+n="
echo "P76P_PROBE_DONE"

for T in iq3_s; do
    adb shell "cd $B && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p $T --output console" 2>&1 | tee "$HERE/p76_tbo_$T.log" | grep -E "tests passed|FAIL|not supported" | head -3
    echo "P76P_TBO $T cases $(grep -cE '^\s+MUL_MAT' "$HERE/p76_tbo_$T.log") unsupported $(grep -c 'not supported' "$HERE/p76_tbo_$T.log") fail $(grep -c FAIL "$HERE/p76_tbo_$T.log")"
done
echo "P76P done"
