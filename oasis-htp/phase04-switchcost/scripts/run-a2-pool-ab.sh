#!/usr/bin/env bash
# W4 stage 2: deploy the W4 build, run the switch cost sweep, then A/B the process wide thread
# pool on the HTP arm with the CPU arm as the same session reference. Runs: cpu, htp pool off
# twice, htp pool on twice, cpu. The pool only changes who owns the threads, so the numbers must
# agree with the pool off arm and the frames must hash the same.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w4}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w4
BUILD="${BUILD_DIR:-D:/tmp/oasis-w3-clean/build-w3-android}"
BIN="${BUILD}/bin/llama-oasis"
SKEL="${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so"
STEPS="${STEPS:-4}"

mkdir -p "${OUT}"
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

echo "== deploy"
HOST_BIN=$(md5sum "${BIN}" | cut -d' ' -f1)
HOST_SKEL=$(md5sum "${SKEL}" | cut -d' ' -f1)
echo "hostbin ${HOST_BIN} $(stat -c%s "${BIN}") bytes"
echo "hostskel ${HOST_SKEL} $(stat -c%s "${SKEL}") bytes"
adb shell "mkdir -p ${DEST}"
adb push "${BIN}"  "${DEST}/llama-oasis" >/dev/null 2>&1
adb push "${SKEL}" "${DEST}/libggml-htp-v81.so" >/dev/null 2>&1
adb shell "chmod 755 ${DEST}/llama-oasis"
GOT=$(adb shell "md5sum ${DEST}/llama-oasis ${DEST}/libggml-htp-v81.so" | tr -d '\r')
echo "${GOT}"
echo "${GOT}" | grep -q "${HOST_BIN}"  || { echo "md5 mismatch bin"; exit 5; }
echo "${GOT}" | grep -q "${HOST_SKEL}" || { echo "md5 mismatch skel"; exit 5; }

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
rpcmem() {
  adb shell "grep -iE 'rpc|ion|dmabuf' /proc/meminfo" | tr -d '\r' | tr '\n' '|'
  echo
}

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
echo "== mem before $(mem)"
echo "== rpcmem before $(rpcmem)"
echo "== sweep"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 ${TO} ./llama-oasis --htp-sweep" 2>&1 | tr -d '\r' > "${OUT}/w4-sweep.log"
echo "== sweep rc ${PIPESTATUS[0]}"
grep -cE "^sweep dispatch" "${OUT}/w4-sweep.log" | sed 's/^/sweep dispatches /'
echo "== mem after sweep $(mem)"

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    echo "${ts} s ${r}"
    sleep 1
  done ) > "${OUT}/w4b.clock.txt" 2>&1 &
SAMP=$!

# t is a function of the step index, not of the step count, so a 4 step run walks the same
# schedule as the first 4 steps of the 100 step run and the reference applies.
COMMON="--model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999"
step() {  # $1=tag $2=htp $3=pool
  local tag=$1 htp=$2 pool=$3
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  echo "== wake $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '\r') at $(date +%H:%M:%S)"
  echo "== mem before run $(mem)"
  adb shell "rm -rf ${DEV}/out/w4b_${tag}"
  echo "== run ${tag} htp=${htp} pool=${pool} at $(date +%H:%M:%S)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=${htp} GGML_OASIS_CPU_POOL=${pool} GGML_HEXAGON_PROFILE=${htp} GGML_SCHED_SPLIT_TIMING=${STEPS} ${TO} ./llama-oasis ${COMMON} --frame-dir ${DEV}/out/w4b_${tag}/frames" 2>&1 | tr -d '\r' > "${OUT}/w4b-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w4b-${tag}.log" | head -6
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w4b_${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  echo "== mem after run $(mem)"
  sleep 30
}

step a1 0 0
step b1 1 0
step b2 1 0
step b3 1 1
step b4 1 1
step a2 0 0
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
bash /d/npu-gate/gate.sh status
echo "== done"
