#!/usr/bin/env bash
# W10 follow up: why the production ratio (1.083 against the W7 record) sits below the W9 short
# window ratio (1.26). Two questions, each answered by a base and a qf32 arm next to each other.
#
# c arms: two frames, 100 denoise steps, so the f01 window is a sustained 100 forward window at
# T=2. This is the same basis as the production runs but inside one pair, so the device drift that
# separates tonight from the W7 night cancels.
# d arms: eight frames, one step, the seven window walk that W9 measured. This repeats the W9 A/B
# on this night and checks that the kernel still delivers what the phase reported.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w10}"
DEV=/data/local/tmp/oasis
GAP="${GAP:-45}"
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"
QF32="GGML_HEXAGON_MM_F32_QF32=1"

mkdir -p "${OUT}"
PROG="${OUT}/ab-progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }
SERIAL=${SERIAL:-100.108.106.81:5555}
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
say "battery $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
say "mem $(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' ')"
adb shell "md5sum ${DEV}/llama-oasis ${DEV}/libggml-htp-v81.so" | tr -d '\r' >> "${PROG}"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1

run_arm() {  # $1 tag, $2 extra env, $3 frames, $4 steps
  local tag=$1 extra=$2 frames=$3 steps=$4 rc
  say "== arm ${tag} start frames ${frames} steps ${steps} extra [${extra}] batt $(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} ${extra} timeout 1200 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${frames} --steps ${steps} --seed 1234 --rel 3e-4 --cos 0.999999" > "${OUT}/ab-${tag}.log" 2>&1
  rc=$?
  say "== arm ${tag} rc ${rc} end batt $(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')"
  grep -E "^(window |PASS|FAIL)" "${OUT}/ab-${tag}.log" >> "${PROG}"
  sleep "${GAP}"
}

# sustained window at T=2, one hundred forwards, the basis the production runs print
run_arm c1 "" 2 100
run_arm c2 "${QF32}" 2 100
# the seven window walk of W9, one forward per window
run_arm d1 "" 8 1
run_arm d2 "${QF32}" 8 1

say "== clocks"
adb shell "for c in 0 6 7; do cat /sys/devices/system/cpu/cpu\$c/cpufreq/scaling_cur_freq; done" | tr -d '\r' | tr '\n' ' ' >> "${PROG}"
say ""
say "battery end $(adb shell "dumpsys battery | grep -E 'level|temperature|status'" | tr -d '\r' | tr '\n' ' ')"
say "procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
