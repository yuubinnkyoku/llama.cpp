#!/usr/bin/env bash
# W10 follow up: the base arm of tonight is slower than the W7 record (1678 against 1538 at T=2).
# This pair says whether that is the binary (W7 5227b6d7d against tonight fc5b02fdc) or the device.
# Both arms run the same command with the shipped f32 kernels; only the pushed binary changes.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w10}"
DEV=/data/local/tmp/oasis
OLD="${OLD_BIN:-/d/tmp/oasis-w6/build-android/bin/llama-oasis}"
NEW="${NEW_BIN:-/d/tmp/oasis-w8/build-android/bin/llama-oasis}"
GAP="${GAP:-45}"
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"

mkdir -p "${OUT}"
PROG="${OUT}/bin-progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }
SERIAL=${SERIAL:-100.108.106.81:5555}
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
wake_state() { adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'; }
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT
adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
adb shell "svc power stayon true" >/dev/null 2>&1
for i in $(seq 1 6); do
  st=$(wake_state); say "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
say "battery $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1

run_arm() {  # $1 tag, $2 host binary
  local tag=$1 bin=$2 rc
  adb push "$(win "${bin}")" "${DEV}/llama-oasis" >/dev/null
  adb shell "chmod 755 ${DEV}/llama-oasis"
  say "== arm ${tag} bin md5 $(md5sum "${bin}" | awk '{print $1}') device $(adb shell "md5sum ${DEV}/llama-oasis" | tr -d '\r' | awk '{print $1}') batt $(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} timeout 900 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 2 --steps 100 --seed 1234 --rel 3e-4 --cos 0.999999" > "${OUT}/bin-${tag}.log" 2>&1
  rc=$?
  say "== arm ${tag} rc ${rc} end batt $(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')"
  grep -E "^(window |PASS|FAIL)" "${OUT}/bin-${tag}.log" >> "${PROG}"
  sleep "${GAP}"
}

run_arm old "${OLD}"
run_arm new "${NEW}"
adb push "$(win "${NEW}")" "${DEV}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEV}/llama-oasis"

say "battery end $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
say "procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
