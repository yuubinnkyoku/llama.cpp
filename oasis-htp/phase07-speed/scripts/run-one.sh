#!/usr/bin/env bash
# W7: one arm, one gate call. MASK selects the op class plan, STEPS the denoise steps, TRACE
# prints the split plan. The script prints the split count, the speed per window, the frame
# hashes, and pulls the frames so the pixels can be compared on the host.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}
MASK="${MASK:-0x1ff}"
STEPS="${STEPS:-100}"
FRAMES="${FRAMES:-2}"
TRACE="${TRACE:-0}"
TAG="${TAG:-m${MASK}}"
EXTRA="${EXTRA:-}"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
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
mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
peak() {
  awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "$1"
}
keep_awake
trap 'adb shell "svc power stayon false" >/dev/null 2>&1; adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1' EXIT
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
for i in $(seq 1 8); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }

hash_of() { md5sum "$1" | awk '{print $1}'; }
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"
echo "bin local $(hash_of "${BUILD}/bin/llama-oasis") device $(adb shell "md5sum ${DEST}/llama-oasis" | tr -d '\r' | awk '{print $1}')"
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf" \
         "${DEV}/refs/f8/actions.bin" "${DEV}/refs/f8/latent_f00.bin"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done

CLOCK="${OUT}/w7${TAG}.clock.txt"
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
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

tenv=""
[ "${TRACE}" = 1 ] && tenv="GGML_SCHED_SPLIT_TRACE=1"
adb shell "rm -rf ${DEV}/out/w7${TAG}"
echo "== run ${TAG} mask ${MASK} steps ${STEPS} trace ${TRACE} extra [${EXTRA}] at $(date +%H:%M:%S) mem $(mem)"
adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_PLAN=${MASK} ${EXTRA} ${tenv} timeout 7200 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w7${TAG}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w7${TAG}.log"
echo "== run ${TAG} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
grep -E "^(oasis: htp|window|PASS|FAIL|f0[0-9])" "${OUT}/w7${TAG}.log" | head -10
echo "== splits $(grep -c '^split .* nodes' "${OUT}/w7${TAG}.log")"
if [ "${TRACE}" = 1 ]; then
  echo "== split pattern"
  grep -o "^split [0-9]*/[0-9]* [A-Za-z0-9]* nodes [0-9]*" "${OUT}/w7${TAG}.log" | head -24
fi
echo "== frames ${TAG} $(adb shell "md5sum ${DEV}/out/w7${TAG}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
rm -rf "${OUT}/frames-${TAG}"
mkdir -p "${OUT}/frames-${TAG}"
for f in $(adb shell "ls ${DEV}/out/w7${TAG}/frames" | tr -d '\r'); do
  adb pull "${DEV}/out/w7${TAG}/frames/${f}" "$(win "${OUT}/frames-${TAG}/${f}")" >/dev/null
  echo "pull ${f} rc $? size $(stat -c %s "${OUT}/frames-${TAG}/${f}" 2>/dev/null || echo missing)"
done
md5sum "${OUT}/frames-${TAG}"/*.bin 2>/dev/null
adb shell "rm -rf ${DEV}/out/w7${TAG}" >/dev/null 2>&1

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "== done"
