#!/usr/bin/env bash
# W5 task C, part 0: deploy the quantized model and take the breakdown that the production
# A/B must not be slowed down by. Deploy, md5 check, load only for both weight files, then
# two 4 step runs per arm with the profile knobs on. The runs are interleaved and repeated,
# so the clock state applies to both arms and each arm has a self consistency pair.
#
# The 4 step reference carries per step dumps, so the tensor gate runs here. The production
# A/B (run-c1-prod-ab.sh) compares frames only, because the 100 step reference has no per
# step dumps.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w5/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
GGUF_LOCAL="${GGUF_LOCAL:-/d/tmp/oasis-w5q/oasis-dit-mixq6.gguf}"
STEPS="${STEPS:-4}"
REL_Q="${REL_Q:-2.5e-1}"
COS_Q="${COS_Q:-0.995}"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

win() { cygpath -m "$1"; }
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
  TO="timeout 600"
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

echo "== push"
mkdir -p "${OUT}"
adb shell "mkdir -p ${DEST}" >/dev/null 2>&1
LIB=$(ls "${BUILD}"/ggml/src/ggml-hexagon/libggml-htp-v*.so 2>/dev/null | head -1)
[ -n "${LIB}" ] || { echo "no htp lib in ${BUILD}"; exit 5; }
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis"
adb shell "chmod 755 ${DEST}/llama-oasis" >/dev/null 2>&1
adb push "$(win "${LIB}")" "${DEST}/libggml-htp-v81.so"
adb push "$(win "${GGUF_LOCAL}")" "${DEST}/oasis-dit-q6.gguf"

hash_of() { md5sum "$1" | awk '{print $1}'; }
check() {  # $1 local path $2 device path
  local l r
  l=$(hash_of "$1")
  r=$(adb shell "md5sum $2" | tr -d '\r' | awk '{print $1}')
  echo "hash $2 local ${l} device ${r}"
  [ "${l}" = "${r}" ] || { echo "hash mismatch for $2"; exit 5; }
}
echo "== md5 check of what this gate run deploys"
check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
check "${LIB}" "${DEST}/libggml-htp-v81.so"
check "${GGUF_LOCAL}" "${DEST}/oasis-dit-q6.gguf"

echo "== device layout"
adb shell "ls -la ${DEV}/models ${DEST} ${DEV}/refs" | tr -d '\r'
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done
[ -n "$(adb shell "ls ${DEST}/refs/roll4/v_f01_s000.bin 2>/dev/null" | tr -d '\r')" ] || \
  { echo "missing ${DEST}/refs/roll4 per step reference"; exit 5; }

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
  done ) > "${OUT}/w5c0.clock.txt" 2>&1 &
SAMP=$!

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }

load() {  # $1 tag, $2 model
  local tag=$1 model=$2
  keep_awake
  echo "== load ${tag} $(basename "${model}") at $(date +%H:%M:%S) mem $(mem)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --load-only" 2>&1 | tr -d '\r' > "${OUT}/w5c0-load-${tag}.log"
  echo "== load ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(dit|vae|mem) " "${OUT}/w5c0-load-${tag}.log" | head -6
  sleep 30
}

prof() {  # $1 tag, $2 model, $3 rel, $4 cos
  local tag=$1 model=$2 rel=$3 cos=$4
  keep_awake
  adb shell "rm -rf ${DEV}/out/w5c0_${tag}"
  echo "== prof ${tag} $(basename "${model}") at $(date +%H:%M:%S) mem $(mem)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_HEXAGON_TIMELINE=1 GGML_HEXAGON_PROFILE=1 GGML_SCHED_SPLIT_TIMING=${STEPS} ${TO} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEST}/refs/roll4 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel ${rel} --cos ${cos} --op-profile --frame-dir ${DEV}/out/w5c0_${tag}/frames --frame-ref ${DEST}/refs/roll4" 2>&1 | tr -d '\r' > "${OUT}/w5c0-${tag}.log"
  echo "== prof ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5c0-${tag}.log" | head -6
  grep -E "^f0[01] " "${OUT}/w5c0-${tag}.log" | head -4
  grep -E "^(v|frame) f0" "${OUT}/w5c0-${tag}.log" | head -6
  echo "== prof ${tag} dispatch $(grep -c 'profile-op MUL_MAT' "${OUT}/w5c0-${tag}.log") dsp_matmul_us $(grep 'profile-op MUL_MAT' "${OUT}/w5c0-${tag}.log" | sed 's/.*usec \([0-9]*\).*/\1/' | awk '{s+=$1} END {print s+0}')"
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w5c0_${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  sleep 60
}

echo "== load only, both weight files"
load f32 "${DEV}/models/oasis-dit-f32.gguf"
load q6 "${DEST}/oasis-dit-q6.gguf"

echo "== profiled 4 step pair, interleaved"
prof p_f32_a "${DEV}/models/oasis-dit-f32.gguf" 3e-4 0.999999
prof p_q6_a "${DEST}/oasis-dit-q6.gguf" "${REL_Q}" "${COS_Q}"
prof p_q6_b "${DEST}/oasis-dit-q6.gguf" "${REL_Q}" "${COS_Q}"
prof p_f32_b "${DEV}/models/oasis-dit-f32.gguf" 3e-4 0.999999

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
adb shell "rm -rf ${DEV}/out/w5c0_*" >/dev/null 2>&1
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
