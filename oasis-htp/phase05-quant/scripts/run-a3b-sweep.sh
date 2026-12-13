#!/usr/bin/env bash
# W5 task A3, second pass: the weight type sweep alone. The smoke run deployed the model and
# the references already; this run only replaces the binary and runs --htp-sweep-quant.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w5/build-android}"
DEST=/data/local/tmp/oasis/w5

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"
win() { cygpath -m "$1"; }

keep_awake() {
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
wake_state() {
  adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'
}
keep_awake
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
for i in $(seq 1 5); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 1
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }

LIB=$(ls "${BUILD}"/ggml/src/ggml-hexagon/libggml-htp-v*.so 2>/dev/null | head -1)
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null 2>&1
adb shell "chmod 755 ${DEST}/llama-oasis" >/dev/null 2>&1
adb push "$(win "${LIB}")" "${DEST}/libggml-htp-v81.so" >/dev/null 2>&1
l=$(md5sum "${BUILD}/bin/llama-oasis" | awk '{print $1}')
r=$(adb shell "md5sum ${DEST}/llama-oasis" | tr -d '\r' | awk '{print $1}')
echo "hash binary local ${l} device ${r}"
[ "${l}" = "${r}" ] || { echo "hash mismatch"; exit 5; }
l=$(md5sum "${LIB}" | awk '{print $1}')
r=$(adb shell "md5sum ${DEST}/libggml-htp-v81.so" | tr -d '\r' | awk '{print $1}')
echo "hash lib local ${l} device ${r}"
[ "${l}" = "${r}" ] || { echo "hash mismatch"; exit 5; }

if adb shell "command -v timeout" 2>/dev/null | grep -q timeout; then TO="timeout 900"; else TO=""; fi
echo "== mem before $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
echo "== sweep at $(date +%H:%M:%S)"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} ${TO} ./llama-oasis --htp-sweep-quant" 2>&1 | tr -d '\r' > "${OUT}/w5a-sweep2.log"
echo "== rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
echo "== mem after $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
grep -c "^sweep dispatch" "${OUT}/w5a-sweep2.log"
bash /d/npu-gate/gate.sh status
echo "== done"
