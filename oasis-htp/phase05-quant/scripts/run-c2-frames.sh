#!/usr/bin/env bash
# W5 task C, part 2: one more quantized production run, only for the frame images. The first
# attempt at the directory pull failed silently, and the second failed loudly: the remote path
# had been sent through cygpath, so adb looked for C:/msys64/data/... This script pulls one file
# at a time, checks the reference pull before the long run, and keeps the device copy if a pull
# fails. The run also gives a third sample of the quantized arm and its frame hash must equal
# the two A/B hashes.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w5}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w5
STEPS="${STEPS:-100}"
REL_Q="${REL_Q:-2.5e-1}"
COS_Q="${COS_Q:-0.995}"
MODEL_Q="${DEST}/oasis-dit-q6.gguf"
TAG=c2

mkdir -p "${OUT}/frames-${TAG}" "${OUT}/ref-steps100"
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
check() {
  local l r
  l=$(hash_of "$1")
  r=$(adb shell "md5sum $2" | tr -d '\r' | awk '{print $1}')
  echo "hash $2 local ${l} device ${r}"
  [ "${l}" = "${r}" ] || { echo "hash mismatch for $2"; exit 5; }
}
check "${GGUF_LOCAL:-/d/tmp/oasis-w5q/oasis-dit-mixq6.gguf}" "${MODEL_Q}"

echo "== pull the reference frames first, to prove the pull path before the long run"
for f in frame_f00.bin frame_f01.bin; do
  adb pull "${DEV}/refs/steps100/${f}" "$(win "${OUT}/ref-steps100/${f}")" >/dev/null 2>&1
  rc=$?
  dev=$(adb shell "md5sum ${DEV}/refs/steps100/${f}" | tr -d '\r' | awk '{print $1}')
  loc=$(md5sum "${OUT}/ref-steps100/${f}" 2>/dev/null | awk '{print $1}')
  echo "ref ${f} rc ${rc} device ${dev} local ${loc}"
  [ -n "${loc}" ] && [ "${dev}" = "${loc}" ] || { echo "reference pull failed, abort"; exit 5; }
done

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${OUT}/w5c2.clock.txt" 2>&1 &
SAMP=$!

mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
keep_awake
adb shell "rm -rf ${DEV}/out/w5c2"
echo "== run ${TAG} at $(date +%H:%M:%S) mem $(mem)"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${MODEL_Q} --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps ${STEPS} --seed 1234 --rel ${REL_Q} --cos ${COS_Q} --frame-dir ${DEV}/out/w5c2/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w5c2-${TAG}.log"
echo "== run ${TAG} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w5c2-${TAG}.log" | head -6
grep -E "^f0[01] " "${OUT}/w5c2-${TAG}.log" | head -4
echo "== frames ${TAG} $(adb shell "md5sum ${DEV}/out/w5c2/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
echo "== device frame dir"
adb shell "ls -la ${DEV}/out/w5c2/frames" | tr -d '\r'
echo "== pull one file at a time"
# adb pull takes the remote path as it is; only the local path goes through cygpath, because
# cygpath would turn /data into C:/msys64/data.
ok=1
for f in frame_f00.bin frame_f01.bin; do
  rm -f "${OUT}/frames-${TAG}/${f}"
  adb pull "${DEV}/out/w5c2/frames/${f}" "$(win "${OUT}/frames-${TAG}/${f}")"
  rc=$?
  sz=$(stat -c %s "${OUT}/frames-${TAG}/${f}" 2>/dev/null || echo missing)
  echo "pull ${f} rc ${rc} size ${sz}"
  [ "${rc}" = 0 ] || ok=0
done
echo "== local md5"
md5sum "${OUT}/frames-${TAG}"/*.bin "${OUT}/ref-steps100"/*.bin
echo "== mem after $(mem)"
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
if [ "${ok}" = 1 ]; then
  adb shell "rm -rf ${DEV}/out/w5c2" >/dev/null 2>&1
else
  echo "pull failed, keeping ${DEV}/out/w5c2 on the device"
fi
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
