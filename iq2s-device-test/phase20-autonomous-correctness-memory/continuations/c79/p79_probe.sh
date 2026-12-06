#!/usr/bin/env bash
# Phase 79: build the activation readback probe, push the lib set and run it on the
# device. Host side. Wrap with:
#   bash /d/npu-gate/gate.sh with --project 27b -- bash p79_probe.sh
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
echo "P79P COMPILE_OK $(stat -c%s "$HERE/p79_probe") B"

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device
bash "$HERE/p79_push.sh" "$BUILD" "$SET" || { echo "P79P PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p79_probe")" "$L/$SET/p79_probe" >/dev/null || { echo "P79P PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p79_probe"

run() {
    echo "P79P == mm_select=${MMSEL:-3} $* =="
    adb logcat -c >/dev/null 2>&1
    adb shell "cd $L/$SET && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=${NHVX:-8} GGML_HEXAGON_MM_SELECT=${MMSEL:-3} GGML_HEXAGON_VERBOSE=1 GGML_LOG_LEVEL=DEBUG ./p79_probe $*" 2>&1 | tee -a "$HERE/p79_probe.log" | grep -vE "^ggml-hex|^0: |^[0-9]: |^$"
    adb logcat -d 2>/dev/null | grep -E "matmul-" | tee -a "$HERE/p79_probe.log"
}

: > "$HERE/p79_probe.log"
MMSEL=1 run iq3_s   dup 64 256 256
MMSEL=1 run iq3_s   id  64 256 256
MMSEL=1 run iq3_xxs id  64 256 256
MMSEL=1 run iq3_xxs dup 64 256 256
echo "P79P_PROBE_DONE"
