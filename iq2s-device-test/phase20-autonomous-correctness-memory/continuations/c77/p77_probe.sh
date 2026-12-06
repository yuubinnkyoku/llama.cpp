#!/usr/bin/env bash
# Phase 77: build the grid IQ identity probe, push the current lib set and run the
# probe plus the test-backend-ops rows of IQ2_S, IQ3_XXS and IQ3_S on the device.
# Host side. Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p77_probe.sh
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c77}
BUILD=${BUILD:-$REPO/build/c77}
SET=${SET:-up77}
B=/data/local/tmp/c46-27b
L=$B/libs
NDK=D:/android-sdk/ndk/29.0.14206865
CXX=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android28-clang++

cd "$REPO" || exit 2
"$CXX" -O2 -std=c++17 -static-libstdc++ -I ggml/include -I ggml/src -I . \
    "$(cygpath -w "$HERE/p77_iq_matrix.cpp")" -o "$(cygpath -w "$HERE/p77_iq_matrix")" \
    -L "$BUILD/bin" -lggml -lggml-base -Wl,-rpath,$L/$SET || { echo "PROBE_COMPILE_FAIL"; exit 2; }
echo "P77P COMPILE_OK $(stat -c%s "$HERE/p77_iq_matrix") B"

bash "$HERE/p77_push.sh" "$BUILD" "$SET" || { echo "P77P PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p77_iq_matrix")" "$L/$SET/p77_iq_matrix" >/dev/null || { echo "P77P PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p77_iq_matrix"

ENVP=""
[ -n "${P77_IQ3_S:-}" ] && ENVP="P77_IQ3_S=$P77_IQ3_S"
echo "P77P == probe =="
adb shell "cd $L/$SET && $ENVP LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./p77_iq_matrix ${PROBE_ARG:-}" 2>&1 | tee "$HERE/p77_probe.log" | grep -E "^tile|^scratch|^==|total_bad|ALLOC|dev |no HTP|r=[ 0-9]+n="
echo "P77P_PROBE_DONE"

if [ "${SKIP_TBO:-0}" = "1" ]; then
    echo "P77P done (tbo skipped)"
    exit 0
fi

for T in iq2_s iq3_xxs iq3_s; do
    adb shell "cd $B && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ${TBO_BIN:-./tbo75/test-backend-ops} test -o MUL_MAT -p $T --output console" 2>&1 | tee "$HERE/p77_tbo_$T.log" | grep -E "tests passed|FAIL|not supported" | head -3
    echo "P77P_TBO $T cases $(grep -cE '^\s+MUL_MAT' "$HERE/p77_tbo_$T.log") unsupported $(grep -c 'not supported' "$HERE/p77_tbo_$T.log") fail $(grep -c FAIL "$HERE/p77_tbo_$T.log")"
done
echo "P77P done"
