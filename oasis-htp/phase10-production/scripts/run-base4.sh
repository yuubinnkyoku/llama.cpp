#!/usr/bin/env bash
# W10 control: the shipped f32 kernels at the production basis for the first three windows, on the
# same night as the qf32 production runs. Four frames, one hundred steps, so f01 to f03 carry the
# same window load as the production runs and the ratio is not diluted by the night difference.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w10}"
DEV=/data/local/tmp/oasis
COOL_C=${COOL_C:-400}
COOL_WAIT=${COOL_WAIT:-1800}
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"

mkdir -p "${OUT}"
PROG="${OUT}/base4-progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }
SERIAL=${SERIAL:-100.108.106.81:5555}
command adb connect "${SERIAL}" >/dev/null 2>&1
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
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
say "battery $(adb shell "dumpsys battery | grep -E 'level|temperature|status|AC powered'" | tr -d '\r' | tr '\n' ' ')"
say "mem $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
adb shell "md5sum ${DEV}/llama-oasis ${DEV}/libggml-htp-v81.so" | tr -d '\r' >> "${PROG}"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1

say "== wait for a cool start, target ${COOL_C} tenths of C, at most ${COOL_WAIT}s"
t0=$(date +%s)
while :; do
  ct=$(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d "")
  say "battery ${ct:-unknown}"
  [ -n "${ct:-}" ] && [ "${ct}" -le "${COOL_C}" ] && break
  [ $(($(date +%s) - t0)) -ge "${COOL_WAIT}" ] && { say "no cool window, start anyway"; break; }
  sleep 30
done

say "== arm b4 start frames 4 steps 100 base kernels"
adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} timeout 1800 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 4 --steps 100 --seed 1234 --rel 3e-4 --cos 0.999999" > "${OUT}/base4.log" 2>&1
say "== arm b4 rc $? end"
sed 's/  */ /g' "${OUT}/base4.log" | grep -E "^(window |frame f0[0-9] wall|PASS|FAIL)" >> "${PROG}"

say "== clocks"
adb shell "for c in 0 6 7; do cat /sys/devices/system/cpu/cpu\$c/cpufreq/scaling_cur_freq; done" | tr -d '\r' | tr '\n' ' ' >> "${PROG}"
say ""
say "battery end $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
say "procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
say "mem end $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
