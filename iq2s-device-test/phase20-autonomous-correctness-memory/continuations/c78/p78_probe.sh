#!/usr/bin/env bash
# Phase 78: build the position probe, push the current lib set and run the shape
# sweep on the device. Host side. Wrap with:
#   bash /d/npu-gate/gate.sh with --project 27b -- bash p78_probe.sh
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c78}
BUILD=${BUILD:-$REPO/build/c78}
SET=${SET:-up78}
B=/data/local/tmp/c46-27b
L=$B/libs
NDK=D:/android-sdk/ndk/29.0.14206865
CXX=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android28-clang++

cd "$REPO" || exit 2
"$CXX" -O2 -std=c++17 -static-libstdc++ -I ggml/include -I ggml/src -I . \
    "$(cygpath -w "$HERE/p78_probe.cpp")" -o "$(cygpath -w "$HERE/p78_probe")" \
    -L "$BUILD/bin" -lggml -lggml-base -Wl,-rpath,$L/$SET || { echo "PROBE_COMPILE_FAIL"; exit 2; }
echo "P78P COMPILE_OK $(stat -c%s "$HERE/p78_probe") B"

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device
bash "$HERE/p78_push.sh" "$BUILD" "$SET" || { echo "P78P PUSH_FAIL"; exit 2; }
adb push "$(cygpath -w "$HERE/p78_probe")" "$L/$SET/p78_probe" >/dev/null || { echo "P78P PROBE_PUSH_FAIL"; exit 2; }
adb shell "chmod 755 $L/$SET/p78_probe"

run() {
    echo "P78P == $* =="
    adb logcat -c >/dev/null 2>&1
    adb shell "cd $L/$SET && LD_LIBRARY_PATH=$L/$SET ADSP_LIBRARY_PATH=$L/$SET GGML_BACKEND_PATH=$L/$SET GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=${NHVX:-8} GGML_HEXAGON_VERBOSE=1 GGML_LOG_LEVEL=DEBUG ${EXTRA_ENV:-} ./p78_probe $*" 2>&1 | tee -a "$HERE/p78_probe.log" | grep -E "^iq|^  bad|^  total_bad|ALLOC|no HTP|init failed"
    adb logcat -d 2>/dev/null | grep -E "p78c|p78q|matmul-|src0-vtcm" | tee -a "$HERE/p78_probe.log"
}

: > "$HERE/p78_probe.log"
run iq3_s   id 64 256 256
if [ "${P78_QUICK:-0}" = "1" ]; then run iq3_xxs id 64 256 256; echo P78P_PROBE_DONE; exit 0; fi
if [ -n "${P78_SWEEP:-}" ]; then
    for spec in $P78_SWEEP; do
        IFS=, read -r nm pt mm kk nn <<< "$spec"
        run "$nm" "$pt" "$mm" "$kk" "$nn"
    done
    echo P78P_PROBE_DONE
    exit 0
fi
run iq3_s   id 32 256 256
run iq3_s   id 64 256 32
run iq3_s   id 64 256 1
run iq3_s   id 64 256 64
run iq3_s   id 64 512 256
run iq3_s   zero 64 256 256
run iq3_xxs id 64 256 256
if [ "${NHVX_SWEEP:-0}" = "1" ]; then
    NHVX=1 run iq3_s id 64 256 256
    NHVX=2 run iq3_s id 64 256 256
    NHVX=4 run iq3_s id 64 256 256
fi
echo "P78P_PROBE_DONE"
