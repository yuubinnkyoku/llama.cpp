#!/usr/bin/env bash
# W5 task D, step 0: find out why the f32 8 frame run stopped after its first window. The run
# printed nothing, so this script first records the state of the stuck process, then kills it,
# then runs three short tests in a bounded time each: a known good q6 control, an 8 frame q6
# single step run that builds every window once, and a 2 step f32 run that reproduces the
# second window in two minutes if the f32 weights are the cause.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
TAG=d0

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

echo "== stuck process state before the kill"
adb shell "for p in \$(pidof llama-oasis); do echo pid \$p; grep -E 'State|VmRSS|VmSwap|Threads' /proc/\$p/status; cat /proc/\$p/wchan; echo; cat /proc/\$p/cmdline | tr '\0' ' '; echo; done" | tr -d '\r'
echo "== threads"
adb shell "for p in \$(pidof llama-oasis); do for t in /proc/\$p/task/*; do printf '%s ' \$(basename \$t); cat \$t/wchan; echo; done; done" | tr -d '\r' | sort | uniq -c | head -20
echo "== kernel messages"
adb shell "dmesg | tail -30" | tr -d '\r' | tail -30
echo "== kill"
adb shell "for p in \$(pidof llama-oasis); do kill -9 \$p; done" | tr -d '\r'
sleep 3
echo "== procs after kill $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem after kill $(mem)"

run() {  # $1 tag, $2 model, $3 frames, $4 steps, $5 limit
  local tag=$1 model=$2 frames=$3 steps=$4 limit=$5
  keep_awake
  echo "== ${tag} frames ${frames} steps ${steps} at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 timeout ${limit} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${frames} --steps ${steps} --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w5${TAG}-${tag}.log"
  echo "== ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|frame|window|PASS|FAIL)" "${OUT}/w5${TAG}-${tag}.log" | tail -8
  echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
  sleep 20
}

run q6_3f_4s "${DEST}/oasis-dit-q6.gguf" 3 4 180
run q6_8f_1s "${DEST}/oasis-dit-q6.gguf" 8 1 300
run f32_3f_2s "${DEV}/models/oasis-dit-f32.gguf" 3 2 240

echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
