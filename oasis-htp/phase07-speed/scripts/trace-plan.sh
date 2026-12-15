#!/usr/bin/env bash
# W7: locate the plan all crash. One mask, two steps, and GGML_SCHED_SPLIT_TRACE so the log ends
# at the split that died.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}
MASK="${MASK:-0xff}"
STEPS="${STEPS:-2}"
FRAMES="${FRAMES:-2}"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
wake_state() {
  adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'
}
keep_awake
trap 'adb shell "svc power stayon false" >/dev/null 2>&1; adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1' EXIT
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
[ "$(wake_state)" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP"

hash_of() { md5sum "$1" | awk '{print $1}'; }
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"
echo "bin local $(hash_of "${BUILD}/bin/llama-oasis") device $(adb shell "md5sum ${DEST}/llama-oasis" | tr -d '\r' | awk '{print $1}')"

adb shell "rm -rf ${DEV}/out/w7trace"
echo "== trace mask ${MASK} at $(date +%H:%M:%S)"
adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_PLAN=${MASK} GGML_SCHED_SPLIT_TRACE=1 timeout 1800 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w7trace/frames" 2>&1 | tr -d '\r' > "${OUT}/w7trace.log"
echo "== trace rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
tail -20 "${OUT}/w7trace.log"
echo "== split lines $(grep -c '^split ' "${OUT}/w7trace.log")"
adb shell "rm -rf ${DEV}/out/w7trace" >/dev/null 2>&1
echo "== done"
