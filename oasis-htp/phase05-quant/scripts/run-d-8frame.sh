#!/usr/bin/env bash
# W5 task D: autoregressive quality over 8 frames at 100 steps per frame. The script runs one
# arm per gate call, because the f32 arm alone is about an hour at the growing temporal window.
# ARM=f32 uses the f32 weights and the W2 gates, ARM=q6 uses the q6 mix and the frozen
# quantization gates, RUNS=2 repeats the arm so the frame hashes prove self consistency.
#
# The action file for 8 frames is built from the same vendor sample the 3 frame reference came
# from, so frames f00 to f02 see exactly the reference actions; frames f03 to f07 extend the
# sequence. The per step dumps only exist at 4 steps, so the reference axis of this run is the
# pixel dump of f00, f01 and f02.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w5/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
ARM="${ARM:-f32}"
RUNS="${RUNS:-1}"
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-100}"
REF_LOCAL="${REF_LOCAL:-/d/tmp/oasis-w5/refs-f8}"
GGUF_Q6="${GGUF_Q6:-/d/tmp/oasis-w5q/oasis-dit-mixq6.gguf}"

case "${ARM}" in
  f32)
    MODEL="${DEV}/models/oasis-dit-f32.gguf"
    REL=3e-4
    COS=0.999999
    TAG=d1
    ;;
  q6)
    MODEL="${DEST}/oasis-dit-q6.gguf"
    REL=2.5e-1
    COS=0.995
    TAG=d2
    ;;
  q8)
    MODEL="${DEST}/oasis-dit-q8.gguf"
    REL=2.5e-1
    COS=0.995
    TAG=d8
    ;;
  *) echo "ARM must be f32, q6 or q8"; exit 2 ;;
esac

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} arm ${ARM} runs ${RUNS} frames ${FRAMES}"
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
  TO="timeout 12000"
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

echo "== refs for 8 frames"
adb shell "mkdir -p ${DEV}/refs/f8" >/dev/null 2>&1
adb push "$(win "${REF_LOCAL}/actions.bin")" "${DEV}/refs/f8/actions.bin" >/dev/null
adb push "$(win "${REF_LOCAL}/latent_f00.bin")" "${DEV}/refs/f8/latent_f00.bin" >/dev/null
check "${REF_LOCAL}/actions.bin" "${DEV}/refs/f8/actions.bin"
check "${REF_LOCAL}/latent_f00.bin" "${DEV}/refs/f8/latent_f00.bin"

check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
check "${LIB}" "${DEST}/libggml-htp-v81.so"
if [ "${ARM}" = "q6" ]; then
  check "${GGUF_Q6}" "${DEST}/oasis-dit-q6.gguf"
elif [ "${ARM}" = "q8" ]; then
  check "${GGUF_Q8:-/d/tmp/oasis-w5q/oasis-dit-mixq8.gguf}" "${DEST}/oasis-dit-q8.gguf"
fi
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done
[ -n "$(adb shell "ls ${DEV}/refs/steps100/frame_f01.bin 2>/dev/null" | tr -d '\r')" ] || \
  { echo "missing ${DEV}/refs/steps100"; exit 5; }

echo "== pull the reference frames before the long run, to prove the pull path"
mkdir -p "${OUT}/ref-steps100"
for f in frame_f00.bin frame_f01.bin frame_f02.bin; do
  if [ -z "$(adb shell "ls ${DEV}/refs/steps100/${f} 2>/dev/null" | tr -d '\r')" ]; then
    echo "reference ${f} absent, the reference axis stops before it"
    continue
  fi
  rm -f "${OUT}/ref-steps100/${f}"
  adb pull "${DEV}/refs/steps100/${f}" "$(win "${OUT}/ref-steps100/${f}")" >/dev/null
  rc=$?
  dev=$(adb shell "md5sum ${DEV}/refs/steps100/${f}" | tr -d '\r' | awk '{print $1}')
  loc=$(md5sum "${OUT}/ref-steps100/${f}" 2>/dev/null | awk '{print $1}')
  echo "ref ${f} rc ${rc} device ${dev} local ${loc}"
  [ "${rc}" = 0 ] && [ "${dev}" = "${loc}" ] || { echo "reference pull failed, abort"; exit 5; }
done

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
swap_probe() {
  adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmSwap' /proc/\$p/status; done" | tr -d '\r' | tr -s ' '
}
peak() {
  awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "$1"
}

CLOCK="${OUT}/w5${TAG}.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    s=$(adb shell "grep pswpout /proc/vmstat" | tr -d '\r' | tr -s ' ')
    u=$(adb shell "for p in \$(pidof llama-oasis); do awk '{print \$14+\$15}' /proc/\$p/stat 2>/dev/null; done" | tr -d '\r' | tr '\n' ' ')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} s ${r}"
    echo "${ts} o ${s}"
    echo "${ts} t ${u}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

run() {  # $1 run tag, $2 model, $3 rel, $4 cos
  local tag=$1 model=$2 rel=$3 cos=$4 f ok=1
  keep_awake
  adb shell "rm -rf ${DEV}/out/w5${tag}"
  echo "== run ${tag} $(basename "${model}") at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${model} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel ${rel} --cos ${cos} --frame-dir ${DEV}/out/w5${tag}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w5${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5${tag}.log" | head -12
  grep -E "^f[0-9][0-9] " "${OUT}/w5${tag}.log" | head -10
  echo "== swap ${tag} $(swap_probe)"
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w5${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  rm -rf "${OUT}/frames-${tag}"
  mkdir -p "${OUT}/frames-${tag}"
  for f in $(adb shell "ls ${DEV}/out/w5${tag}/frames" | tr -d '\r'); do
    adb pull "${DEV}/out/w5${tag}/frames/${f}" "$(win "${OUT}/frames-${tag}/${f}")" >/dev/null
    rc=$?
    echo "pull ${f} rc ${rc} size $(stat -c %s "${OUT}/frames-${tag}/${f}" 2>/dev/null || echo missing)"
    [ "${rc}" = 0 ] || ok=0
  done
  md5sum "${OUT}/frames-${tag}"/*.bin
  if [ "${ok}" = 1 ]; then
    adb shell "rm -rf ${DEV}/out/w5${tag}" >/dev/null 2>&1
  else
    echo "pull failed, keeping ${DEV}/out/w5${tag} on the device"
  fi
  sleep 60
}

run "${TAG}" "${MODEL}" "${REL}" "${COS}"
if [ "${RUNS}" = "2" ]; then
  run "${TAG}b" "${MODEL}" "${REL}" "${COS}"
fi

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
