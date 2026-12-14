#!/usr/bin/env bash
# W5 task D, step 0c: a short f32 pilot over all eight windows, with a pty so the log grows while
# the run is in flight. The first attempt at the 8 frame run was killed on the wrong evidence:
# the CLI block buffers its output when stdout is a pipe, and the FastRPC waits that looked like
# a stall are the normal state of the main thread while a DSP batch runs. A shorter run at the
# same window sequence gives the per window cost, so the long run has an expected time.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
TAG=d0c

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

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
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
for i in 1 2 3; do
  [ "$(wake_state)" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 2; }
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }
mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
echo "== mem start $(mem)"

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} s ${r}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${OUT}/w5${TAG}.clock.txt" 2>&1 &
SAMP=$!

run() {  # $1 tag, $2 frames, $3 steps, $4 limit
  local tag=$1 frames=$2 steps=$3 limit=$4
  keep_awake
  echo "== ${tag} frames ${frames} steps ${steps} at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 timeout -s KILL ${limit} ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${frames} --steps ${steps} --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w5${TAG}-${tag}.log"
  echo "== ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|frame|window|PASS|FAIL)" "${OUT}/w5${TAG}-${tag}.log" | tail -20
  echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
  sleep 20
}

run p8f_1s 8 1 300
run p8f_3s 8 3 900

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
