#!/usr/bin/env bash
# W4 task A1: decompose the per switch cost with the instruments that already exist.
# Per HTP split the host timeline prints submit_us (batch build + dspqueue_write) and wait_us
# (blocking dspqueue_read, so the DSP wake and the kernel are both in it), the DSP prints the
# batch usec it spent computing, and the scheduler prints the full host time of every split.
# Runs: cpu, htp, htp. The two htp runs have to agree before the numbers are used.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w4}"
mkdir -p "${OUT}"
DEV=/data/local/tmp/oasis
STEPS="${STEPS:-4}"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "settings put system screen_off_timeout 1800000" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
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
echo "== deployed binary"
WANT_BIN=8ee8232ca682fb6cd50a122c945e44db
WANT_SKEL=05240d4d52ad79b23948c9f703c86b3d
GOT=$(adb shell "md5sum ${DEV}/htp/llama-oasis ${DEV}/htp/libggml-htp-v81.so" | tr -d '\r')
echo "${GOT}"
echo "${GOT}" | grep -q "${WANT_BIN}" || { echo "deployed binary is not the W3 clean build"; exit 5; }
echo "${GOT}" | grep -q "${WANT_SKEL}" || { echo "deployed skel is not the W3 clean build"; exit 5; }

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    sleep 1
  done ) > "${OUT}/w4a.clock.txt" 2>&1 &
SAMP=$!

# --smoke: synthetic actions and latent, so the run needs no reference files. The graph and
# every matmul are the same; only the data differs, and no comparison work is added.
COMMON="--model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --smoke --frames 2 --steps ${STEPS} --seed 1234"
step() {  # $1=tag $2=htp gate value
  local tag=$1 gate=$2
  local ENVS=""
  if [ "${gate}" = "1" ]; then
    ENVS="GGML_OASIS_HTP_MM=1 GGML_HEXAGON_TIMELINE=1 GGML_HEXAGON_PROFILE=1 GGML_SCHED_SPLIT_TIMING=${STEPS}"
    ENVS="${ENVS} --op-profile"
  else
    ENVS="GGML_SCHED_SPLIT_TIMING=${STEPS} --op-profile"
  fi
  local ENVSTR="" ARGSTR=""
  for tok in ${ENVS}; do
    case "${tok}" in
      GGML_*) ENVSTR="${ENVSTR} ${tok}" ;;
      *)      ARGSTR="${ARGSTR} ${tok}" ;;
    esac
  done
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  echo "== wake $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '\r') at $(date +%H:%M:%S)"
  adb shell "rm -rf ${DEV}/out/w4a_${tag}"
  echo "== run ${tag} htp=${gate} env[${ENVSTR}] args[${ARGSTR}] at $(date +%H:%M:%S)"
  adb shell "cd ${DEV}/htp && ADSP_LIBRARY_PATH=${DEV}/htp OASIS_THREADS=8${ENVSTR} ${TO} ./llama-oasis ${COMMON}${ARGSTR} --frame-dir ${DEV}/out/w4a_${tag}/frames" 2>&1 | tr -d '\r' > "${OUT}/w4a-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -cE "^ggml-hex: .* profile-op OPBATCH" "${OUT}/w4a-${tag}.log" | sed 's/^/batches /'
  grep -cE "^ggml-hex: .* timeline" "${OUT}/w4a-${tag}.log" | sed 's/^/splits /'
  grep -E "^(threads|frame|window|PASS|FAIL)" "${OUT}/w4a-${tag}.log" | head -20
  sleep 60
}

step a1 0
step b1 1
step b2 1
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== done"
