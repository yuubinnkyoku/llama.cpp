#!/usr/bin/env bash
# Phase 79 goal 1 check: identity probe over the shapes that failed in Phase 78, on the
# HMX and the HVX path, then the test-backend-ops MUL_MAT rows of the tiled IQ types.
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p79_verify.sh
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c79}
BUILD=${BUILD:-$REPO/build/c79}
SET=${SET:-up79}
B=/data/local/tmp/c46-27b
L=$B/libs
NDK=D:/android-sdk/ndk/29.0.14206865
CXX=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android28-clang++

cd "$REPO" || exit 2
"$CXX" -O2 -std=c++17 -static-libstdc++ -I ggml/include -I ggml/src -I . \
    "$(cygpath -w "$HERE/p79_probe.cpp")" -o "$(cygpath -w "$HERE/p79_probe")" \
    -L "$BUILD/bin" -lggml -lggml-base -Wl,-rpath,$L/$SET || { echo "PROBE_COMPILE_FAIL"; exit 2; }
echo "P79V COMPILE_OK"

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device
bash "$HERE/p79_push.sh" "$BUILD" "$SET" || { echo "P79V PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p79_probe")" "$L/$SET/p79_probe" >/dev/null || { echo "P79V PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p79_probe"

probe() {
    local mmsel=$1; shift
    adb shell "cd $L/$SET && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 GGML_HEXAGON_MM_SELECT=$mmsel ./p79_probe $*" 2>&1 \
        | grep -E "^iq|total_bad" | tr '\n' '|'
    echo " <- mm_select=$mmsel $*"
}

tbo() {
    adb shell "cd $B && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo78/test-backend-ops test -o MUL_MAT -p $1 --output console" 2>&1 \
        | grep -E "tests passed|FAIL" | tr '\n' '|'
    echo " <- tbo $1"
}

echo "== P79V probe sweep (identity) =="
for mmsel in 1 3; do
    probe $mmsel iq3_s   id 64 256 256
    probe $mmsel iq3_s   id 32 256 256
    probe $mmsel iq3_s   id 64 512 256
    probe $mmsel iq3_s   id 64 256 1
    probe $mmsel iq3_s   id 64 256 8
    probe $mmsel iq3_s   id 64 256 32
    probe $mmsel iq3_s   id 64 256 64
    probe $mmsel iq3_s   id 128 512 128
    probe $mmsel iq3_xxs id 64 256 256
done

echo "== P79V test-backend-ops MUL_MAT =="
for t in iq3_s iq3_xxs iq2_s iq2_xs iq2_xxs; do
    tbo $t
done
echo "P79V_DONE"
