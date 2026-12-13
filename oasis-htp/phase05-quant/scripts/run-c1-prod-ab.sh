#!/usr/bin/env bash
# W5 task C: production shape A/B/A/B at 100 steps per frame, f32 HTP against quantized HTP,
# both with the process wide thread pool. Two runs per arm, so each arm has its own self
# consistency pair, and the per step parity gate runs in every arm.
#
# The gate thresholds are arguments because the quantization gate is frozen by the owner, not
# by this script: REL, COS, PSNR for the quantized arm, and the f32 arm keeps the W2 frozen
# values. Frame hashes and the frame images come out of the same runs.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
STEPS="${STEPS:-100}"
MODEL_Q="${MODEL_Q:-${DEST}/oasis-dit-q6.gguf}"
REL_Q="${REL_Q:-2.5e-1}"
COS_Q="${COS_Q:-0.995}"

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

GOT=$(adb shell "md5sum ${DEST}/llama-oasis ${DEST}/libggml-htp-v81.so ${MODEL_Q}" | tr -d '\r')
echo "${GOT}"

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
swap_probe() {
  local pid
  pid=$(adb shell "pidof llama-oasis" | tr -d '\r' | awk '{print $1}')
  [ -n "${pid}" ] || return 0
  adb shell "grep -E 'VmSwap' /proc/${pid}/status" | tr -d '\r' | tr -s ' '
}

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    s=$(adb shell "grep pswpout /proc/vmstat" | tr -d '\r' | tr -s ' ')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} s ${r}"
    echo "${ts} o ${s}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${OUT}/w5c.clock.txt" 2>&1 &
SAMP=$!

step() {  # $1 tag, $2 rel, $3 cos, $4 model
  local tag=$1 rel=$2 cos=$3 model=$4
  keep_awake
  echo "== wake $(wake_state) at $(date +%H:%M:%S)"
  echo "== mem before run ${tag} $(mem)"
  adb shell "rm -rf ${DEV}/out/w5c_${tag}"
  echo "== run ${tag} model $(basename "${model}") rel ${rel} cos ${cos} at $(date +%H:%M:%S)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel ${rel} --cos ${cos} --op-profile --frame-dir ${DEV}/out/w5c_${tag}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w5c-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5c-${tag}.log" | head -6
  grep -E "^f0[01] " "${OUT}/w5c-${tag}.log" | head -4
  echo "== swap ${tag} $(swap_probe)"
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w5c_${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  echo "== mem after run ${tag} $(mem)"
  sleep 60
}

step a1 3e-4 0.999999 "${DEV}/models/oasis-dit-f32.gguf"
step b1 "${REL_Q}" "${COS_Q}" "${MODEL_Q}"
step b2 "${REL_Q}" "${COS_Q}" "${MODEL_Q}"
step a2 3e-4 0.999999 "${DEV}/models/oasis-dit-f32.gguf"
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
bash /d/npu-gate/gate.sh status
echo "== done"
