#!/usr/bin/env bash
# W7: does the DSP side plan pay? One gate call, two arms of the production step count:
# arm a is the W6 path (matmuls only), arm b gives the DSP every node it accepts
# (GGML_OASIS_HTP_PLAN=MASK). Arm a must reproduce the W6 frame hashes, so the run also proves
# that the added switch is output invariant when it is off. Arm b is compared against arm a.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}
FRAMES="${FRAMES:-2}"
STEPS="${STEPS:-100}"
SEED="${SEED:-1234}"
TAG="${TAG:-a}"
MASK="${MASK:-0x1ff}"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} frames ${FRAMES} steps ${STEPS}"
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
if adb shell "command -v timeout" 2>/dev/null | grep -q timeout; then
  TO="timeout 7200"
else
  TO=""
fi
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

echo "== deploy"
adb shell "chmod 755 ${DEST} 2>/dev/null; ls ${DEST} >/dev/null" || { echo "no ${DEST}"; exit 5; }
adb shell "test -f ${DEST}/llama-oasis && md5sum ${DEST}/llama-oasis" | tr -d '\r'
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"
check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
adb push "$(win "${LIB}")" "${DEST}/libggml-htp-v81.so" >/dev/null
check "${LIB}" "${DEST}/libggml-htp-v81.so"
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf" \
         "${DEV}/refs/f8/actions.bin" "${DEV}/refs/f8/latent_f00.bin" \
         "${DEV}/refs/steps100/frame_f00.bin" "${DEV}/refs/steps100/frame_f01.bin"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done
echo "== inputs present"

CLOCK="${OUT}/w7${TAG}.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    u=$(adb shell "for p in \$(pidof llama-oasis); do awk '{print \$14+\$15}' /proc/\$p/stat 2>/dev/null; done" | tr -d '\r' | tr '\n' ' ')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} s ${r}"
    echo "${ts} t ${u}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

run() {  # $1 tag, $2 extra env (may be empty)
  local tag=$1 extra=$2
  keep_awake
  adb shell "rm -rf ${DEV}/out/w7${tag}"
  echo "== run ${tag} env [${extra}] at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${extra} ${TO} ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed ${SEED} --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w7${tag}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w7${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(threads|oasis: htp|window|PASS|FAIL)" "${OUT}/w7${tag}.log" | head -14
  grep -E "^f[0-9][0-9] " "${OUT}/w7${tag}.log" | head -6
  echo "== frames ${tag} $(adb shell "md5sum ${DEV}/out/w7${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  rm -rf "${OUT}/frames-${tag}"
  mkdir -p "${OUT}/frames-${tag}"
  for f in $(adb shell "ls ${DEV}/out/w7${tag}/frames" | tr -d '\r'); do
    adb pull "${DEV}/out/w7${tag}/frames/${f}" "$(win "${OUT}/frames-${tag}/${f}")" >/dev/null
    echo "pull ${f} rc $? size $(stat -c %s "${OUT}/frames-${tag}/${f}" 2>/dev/null || echo missing)"
  done
  md5sum "${OUT}/frames-${tag}"/*.bin 2>/dev/null
}

run a ""
sleep 60
run b "GGML_OASIS_HTP_PLAN=${MASK}"

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "== done"
