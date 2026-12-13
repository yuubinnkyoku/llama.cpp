#!/usr/bin/env bash
# W5 task A3: does the quantized graph run on the HTP, what does one dispatch of each
# weight type cost, and what does the smaller weight set do to the memory? One script
# covers push, hash check, load, sweep, short rollout and cleanup, because the gate rules
# make one measurement one script.
#
# The rollout uses the 4 step, 3 frame reference the host gates use, so the run also gives
# a first numerical signal before the quantization gate is frozen.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w5/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
GGUF_LOCAL="${GGUF_LOCAL:-/d/tmp/oasis-w5q/oasis-dit-mixq6.gguf}"
REF_LOCAL="${REF_LOCAL:-/d/tmp/oasis-w2b/ref-a}"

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
  TO="timeout 1800"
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

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
echo "== push"
adb shell "mkdir -p ${DEST}/refs/roll4" >/dev/null 2>&1
# adb is a Windows binary: it cannot read the msys form of a path.
win() { cygpath -m "$1"; }
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null 2>&1
adb shell "chmod 755 ${DEST}/llama-oasis" >/dev/null 2>&1
LIB=$(ls "${BUILD}"/ggml/src/ggml-hexagon/libggml-htp-v*.so 2>/dev/null | head -1)
[ -n "${LIB}" ] || { echo "no htp lib in ${BUILD}"; exit 5; }
adb push "$(win "${LIB}")" "${DEST}/libggml-htp-v81.so" >/dev/null 2>&1
adb push "$(win "${GGUF_LOCAL}")" "${DEST}/oasis-dit-q6.gguf" >/dev/null 2>&1
adb push "$(win "${REF_LOCAL}")/." "${DEST}/refs/roll4/" >/dev/null 2>&1
echo "== device layout"
adb shell "ls -la ${DEST} ${DEST}/refs/roll4 | head -20" | tr -d '\r'

hash_of() { md5sum "$1" | awk '{print $1}'; }
check() {  # $1 local path $2 device path
  local l r
  l=$(hash_of "$1")
  r=$(adb shell "md5sum $2" | tr -d '\r' | awk '{print $1}')
  echo "hash $2 local ${l} device ${r}"
  [ "${l}" = "${r}" ] || { echo "hash mismatch for $2"; exit 5; }
}
check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
check "${LIB}" "${DEST}/libggml-htp-v81.so"
check "${GGUF_LOCAL}" "${DEST}/oasis-dit-q6.gguf"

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
  done ) > "${OUT}/w5a.clock.txt" 2>&1 &
SAMP=$!

run() {  # $1 tag, uses ARGS
  local tag=$1
  keep_awake
  echo "== wake $(wake_state) at $(date +%H:%M:%S)"
  echo "== mem before ${tag} $(mem)"
  adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis ${ARGS}" 2>&1 | tr -d '\r' > "${OUT}/w5a-${tag}.log"
  echo "== rc ${tag} ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  echo "== mem after ${tag} $(mem)"
}

echo "== A3 load only, quantized weights on the HTP"
ARGS="--model ${DEST}/oasis-dit-q6.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --load-only"
run load
grep -E "^(oasis|mem|dit hp|vae hp)" "${OUT}/w5a-load.log" | head -10
tail -4 "${OUT}/w5a-load.log"

echo "== A3 weight type sweep"
ARGS="--htp-sweep-quant"
run sweep
grep -c "^sweep dispatch" "${OUT}/w5a-sweep.log"

echo "== A3 short rollout on the HTP"
ARGS="--model ${DEST}/oasis-dit-q6.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEST}/refs/roll4 --rollout --frames 3 --steps 4 --seed 1234 --frame-dir ${DEV}/out/w5a/frames --frame-ref ${DEST}/refs/roll4"
run roll
grep -E "^(PASS|FAIL|window|frame f)" "${OUT}/w5a-roll.log" | head -12
grep -E "^f0[0-2] " "${OUT}/w5a-roll.log" | head -4
echo "== frames $(adb shell "md5sum ${DEV}/out/w5a/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
adb shell "rm -rf ${DEV}/out/w5a" >/dev/null 2>&1
bash /d/npu-gate/gate.sh status
echo "== done"
