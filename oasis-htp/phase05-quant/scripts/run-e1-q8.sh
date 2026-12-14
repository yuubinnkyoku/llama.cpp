#!/usr/bin/env bash
# W5 task E: the q8 mix at the production shape. One gate run deploys the file and checks the
# md5 on both sides, then times two 100 step runs and one profiled 4 step run for the DSP
# breakdown. The timed runs carry no --op-profile: that flag prints one block per CPU segment,
# 167 per forward, through the adb pipe.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w5/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
STEPS="${STEPS:-100}"
REL_Q="${REL_Q:-2.5e-1}"
COS_Q="${COS_Q:-0.995}"
GGUF_LOCAL="${GGUF_LOCAL:-/d/tmp/oasis-w5q/oasis-dit-mixq8.gguf}"
MODEL_Q="${DEST}/oasis-dit-q8.gguf"
TAG=e1
PUSH="${PUSH:-1}"
RUN_TAGS="${RUN_TAGS:-e1 e2}"
PROFILE="${PROFILE:-1}"
TAGSUF="${TAGSUF:-}"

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

hash_of() { md5sum "$1" | awk '{print $1}'; }
check() {  # $1 local path, $2 device path
  local l r
  l=$(hash_of "$1")
  r=$(adb shell "md5sum $2" | tr -d '\r' | awk '{print $1}')
  echo "hash $2 local ${l} device ${r}"
  [ "${l}" = "${r}" ] || { echo "hash mismatch for $2"; exit 5; }
}
LIB=$(ls "${BUILD}"/ggml/src/ggml-hexagon/libggml-htp-v*.so 2>/dev/null | head -1)
[ -n "${LIB}" ] || { echo "no htp lib in ${BUILD}"; exit 5; }

echo "== push q8 and check the deployed set"
if [ "${PUSH}" = 1 ]; then adb push "$(win "${GGUF_LOCAL}")" "${MODEL_Q}" >/dev/null; fi
check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
check "${LIB}" "${DEST}/libggml-htp-v81.so"
check "${GGUF_LOCAL}" "${MODEL_Q}"
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done
[ -n "$(adb shell "ls ${DEV}/refs/steps100/frame_f01.bin 2>/dev/null" | tr -d '\r')" ] || \
  { echo "missing ${DEV}/refs/steps100"; exit 5; }
[ -n "$(adb shell "ls ${DEST}/refs/roll4/v_f01_s000.bin 2>/dev/null" | tr -d '\r')" ] || \
  { echo "missing ${DEST}/refs/roll4"; exit 5; }

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
swap_probe() {
  adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmSwap' /proc/\$p/status; done" | tr -d '\r' | tr -s ' '
}
peak() {  # $1 clock log
  awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "$1"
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
  done ) > "${OUT}/w5e${TAGSUF}.clock.txt" 2>&1 &
SAMP=$!

echo "== load only q8 at $(date +%H:%M:%S) mem $(mem)"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${MODEL_Q} --vae ${DEV}/models/oasis-vae-f32.gguf --load-only" 2>&1 | tr -d '\r' > "${OUT}/w5e${TAGSUF}-load.log"
echo "== load rc ${PIPESTATUS[0]} mem $(mem)"
grep -E "^(dit|vae|mem) " "${OUT}/w5e${TAGSUF}-load.log" | head -6
sleep 30

run() {  # $1 tag
  local tag=$1
  keep_awake
  adb shell "rm -rf ${DEV}/out/w5e_${tag}"
  echo "== run ${tag} at $(date +%H:%M:%S) mem $(mem)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${MODEL_Q} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel ${REL_Q} --cos ${COS_Q} --frame-dir ${DEV}/out/w5e_${tag}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w5e-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5e-${tag}.log" | head -6
  grep -E "^f0[01] " "${OUT}/w5e-${tag}.log" | head -4
  echo "== swap ${tag} $(swap_probe)"
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w5e_${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  rm -rf "${OUT}/frames-${tag}"
  mkdir -p "${OUT}/frames-${tag}"
  local ok=1 f rc
  for f in frame_f00.bin frame_f01.bin; do
    adb pull "${DEV}/out/w5e_${tag}/frames/${f}" "$(win "${OUT}/frames-${tag}/${f}")" >/dev/null
    rc=$?
    echo "pull ${f} rc ${rc} size $(stat -c %s "${OUT}/frames-${tag}/${f}" 2>/dev/null || echo missing)"
    [ "${rc}" = 0 ] || ok=0
  done
  md5sum "${OUT}/frames-${tag}"/*.bin
  if [ "${ok}" = 1 ]; then
    adb shell "rm -rf ${DEV}/out/w5e_${tag}" >/dev/null 2>&1
  fi
  sleep 60
}

echo "== two timed production runs"
for t in ${RUN_TAGS}; do run "${t}"; done

if [ "${PROFILE}" = 1 ]; then
echo "== profiled 4 step run for the DSP breakdown"
keep_awake
adb shell "rm -rf ${DEV}/out/w5e_p"
echo "== prof at $(date +%H:%M:%S) mem $(mem)"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_HEXAGON_TIMELINE=1 GGML_HEXAGON_PROFILE=1 GGML_SCHED_SPLIT_TIMING=4 ${TO} ./llama-oasis --model ${MODEL_Q} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEST}/refs/roll4 --rollout --frames 2 --steps 4 --seed 1234 --rel ${REL_Q} --cos ${COS_Q} --op-profile --frame-dir ${DEV}/out/w5e_p/frames --frame-ref ${DEST}/refs/roll4" 2>&1 | tr -d '\r' > "${OUT}/w5e-p_q8.log"
echo "== prof rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5e-p_q8.log" | head -6
grep -E "^f0[01] " "${OUT}/w5e-p_q8.log" | head -4
echo "== prof dispatch $(grep -c 'profile-op MUL_MAT' "${OUT}/w5e-p_q8.log") dsp_matmul_us $(grep 'profile-op MUL_MAT' "${OUT}/w5e-p_q8.log" | sed 's/.*usec \([0-9]*\).*/\1/' | awk '{s+=$1} END {print s+0}')"
adb shell "rm -rf ${DEV}/out/w5e_p" >/dev/null 2>&1
fi

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${OUT}/w5e${TAGSUF}.clock.txt"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
