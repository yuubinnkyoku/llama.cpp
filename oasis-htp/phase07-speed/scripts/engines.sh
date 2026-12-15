#!/usr/bin/env bash
# W7: two numbers the plan needs. First the cpu only arm at every window length, which is the
# whole cpu side of the same graph; second the dsp profile, which is the device side time of every
# matmul. Together they say which engine the forward is waiting on.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}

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
for i in $(seq 1 8); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }

adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"

echo "== arm cpu at $(date +%H:%M:%S)"
adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_CPU_POOL=1 timeout 3600 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 8 --steps 1 --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w7cpu.log"
echo "== arm cpu rc ${PIPESTATUS[0]}"
grep -E "^(oasis: htp|window)" "${OUT}/w7cpu.log" | head -10
sleep 30

echo "== arm dsp profile at $(date +%H:%M:%S)"
adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_HEXAGON_PROFILE=3 timeout 3600 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 8 --steps 1 --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w7dsp.log"
echo "== arm dsp rc ${PIPESTATUS[0]}"
grep -E "^(window)" "${OUT}/w7dsp.log" | head -10
echo "== profile lines $(grep -c 'profile-op' "${OUT}/w7dsp.log")"
grep "profile-op" "${OUT}/w7dsp.log" | head -3
echo "== done"
