#!/usr/bin/env bash
# W10 control: the shipped f32 kernels at full production length, on the same night as the two qf32
# production runs. Eight frames, one hundred steps, so the window times are directly comparable to
# run 1 and run 2 and the kernel gain is measured inside one night instead of across two.
#
# The run refuses to start after 01:50, because the W7.3 night window needs the gate at 03:00.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w10}"
DEV=/data/local/tmp/oasis
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"
DEADLINE="${DEADLINE:-0150}"

mkdir -p "${OUT}"
PROG="${OUT}/baseprod-progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }
now=$(date +%H%M)
if [ "${now}" -gt "${DEADLINE}" ]; then
  say "skipping, the clock is ${now} and the deadline is ${DEADLINE}"
  exit 7
fi
SERIAL=${SERIAL:-100.108.106.81:5555}
command adb connect "${SERIAL}" >/dev/null 2>&1
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
wake_state() { adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'; }
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
  adb shell "touch ${DEV}/stop.sample" >/dev/null 2>&1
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
say "uptime $(adb shell cat /proc/uptime | tr -d '\r')"
adb shell "md5sum ${DEV}/llama-oasis ${DEV}/libggml-htp-v81.so" | tr -d '\r' >> "${PROG}"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1

adb push "$(win "${OUT}/../w8/oasis-htp/phase10-production/scripts/sampler.sh")" "${DEV}/sample.sh" >/dev/null 2>&1 || \
  adb push "$(win "/d/tmp/oasis-w8/oasis-htp/phase10-production/scripts/sampler.sh")" "${DEV}/sample.sh" >/dev/null 2>&1
adb shell "rm -f ${DEV}/trace.txt ${DEV}/stop.sample" >/dev/null 2>&1
adb shell "setsid sh ${DEV}/sample.sh > ${DEV}/trace.txt 2>&1 < /dev/null &" >/dev/null 2>&1
sleep 8
say "sampler lines $(adb shell "wc -l < ${DEV}/trace.txt" | tr -d '\r')"

say "== arm baseprod start frames 8 steps 100 shipped kernels"
adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} timeout 3600 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 8 --steps 100 --seed 1234 --rel 3e-4 --cos 0.999999" > "${OUT}/baseprod.log" 2>&1
say "== arm baseprod rc $? end"
adb shell "touch ${DEV}/stop.sample" >/dev/null 2>&1
sed 's/  */ /g' "${OUT}/baseprod.log" | grep -E "^(window |frame f0[0-9] wall|PASS|FAIL)" >> "${PROG}"
adb pull "${DEV}/trace.txt" "$(win "${OUT}/baseprod-sample.txt")" >/dev/null 2>&1
say "trace $(stat -c %s "${OUT}/baseprod-sample.txt" 2>/dev/null || echo missing) bytes"

say "battery end $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
say "procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
say "mem end $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
