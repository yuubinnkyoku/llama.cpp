#!/usr/bin/env bash
# W4 task B: production shape A/B/A/B at 100 steps per frame with the process wide thread pool
# on the HTP arm, plus the CPU arm as the reference. Two runs per arm, so each arm has its own
# self consistency pair, and the per step parity gate runs in every arm.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w4}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w4
STEPS="${STEPS:-100}"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

# A 100 step frame runs for minutes, longer than a short run needed. A dozing screen clamps cpu0
# to 883 and then 768 MHz, which invalidates a run, so hold the screen awake and check it.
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
if adb shell "command -v timeout" 2>/dev/null | grep -q timeout; then
  TO="timeout 2400"
else
  TO=""
fi
echo "timeout wrapper ${TO:-none}"
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"

echo "== preflight awake check"
for i in $(seq 1 10); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }

GOT=$(adb shell "md5sum ${DEST}/llama-oasis ${DEST}/libggml-htp-v81.so" | tr -d '\r')
echo "${GOT}"
echo "${GOT}" | grep -q 1ce94671560a2dcfaa344c2bf82a91a6 || { echo "deployed binary is not the W4 build"; exit 5; }

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    echo "${ts} s ${r}"
    sleep 1
  done ) > "${OUT}/w4c.clock.txt" 2>&1 &
SAMP=$!

COMMON="--model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999 --frame-ref ${DEV}/refs/steps100"
step() {  # $1=tag $2=htp $3=pool
  local tag=$1 htp=$2 pool=$3
  keep_awake
  echo "== wake $(wake_state) at $(date +%H:%M:%S)"
  echo "== mem before run $(mem)"
  adb shell "rm -rf ${DEV}/out/w4c_${tag}"
  echo "== run ${tag} htp=${htp} pool=${pool} at $(date +%H:%M:%S)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=${htp} GGML_OASIS_CPU_POOL=${pool} GGML_SCHED_SPLIT_TIMING=${STEPS} ${TO} ./llama-oasis ${COMMON} --frame-dir ${DEV}/out/w4c_${tag}/frames" 2>&1 | tr -d '\r' > "${OUT}/w4c-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w4c-${tag}.log" | head -6
  grep -E "^f0[01] " "${OUT}/w4c-${tag}.log" | head -4
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w4c_${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  echo "== mem after run $(mem)"
  sleep 60
}

step a1 0 0
step b1 1 1
step b2 1 1
step a2 0 0
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
bash /d/npu-gate/gate.sh status
echo "== done"
