#!/usr/bin/env bash
# W5 task D, step 0b: the 8 frame f32 run stalled after its first window, inside FastRPC. The
# window size is not the cause: q6 built windows T=2 to T=8 in one step each, and f32 built a
# second window in two steps. This script narrows the cause to the step count: the known good
# 100 step single window first, then 100 steps with a second window, with a watcher that dumps
# the thread states while the second run is in flight.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
TAG=d0b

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

run() {  # $1 tag, $2 model, $3 frames, $4 steps, $5 limit
  local tag=$1 model=$2 frames=$3 steps=$4 limit=$5
  keep_awake
  echo "== ${tag} frames ${frames} steps ${steps} at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 timeout -s KILL ${limit} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${frames} --steps ${steps} --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w5${TAG}-${tag}.log"
  echo "== ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|frame|window|PASS|FAIL)" "${OUT}/w5${TAG}-${tag}.log" | tail -8
  echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
  sleep 20
}

( for i in $(seq 1 30); do
    sleep 20
    ts=$(date +%H:%M:%S)
    st=$(adb shell "for p in \$(pidof llama-oasis); do printf '%s ' \$p; grep -E '^State' /proc/\$p/status; done" | tr -d '\r' | tr '\n' ' ')
    th=$(adb shell "for p in \$(pidof llama-oasis); do for t in /proc/\$p/task/*; do cat \$t/wchan; echo; done; done" | tr -d '\r' | sort | uniq -c | tr '\n' ' ')
    echo "${ts} state ${st:-none} wchan ${th:-none}"
  done ) > "${OUT}/w5${TAG}-threads.txt" 2>&1 &
WATCH=$!

run ctrl_2f_100s "${DEST}/oasis-dit-q6.gguf" 2 100 400
run repro_3f_100s "${DEST}/oasis-dit-q6.gguf" 3 100 700

kill "${WATCH}" 2>/dev/null
wait "${WATCH}" 2>/dev/null
echo "== thread states at the end of the repro"
tail -6 "${OUT}/w5${TAG}-threads.txt"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
