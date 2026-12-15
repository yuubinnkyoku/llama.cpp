#!/usr/bin/env bash
# W7 probe: the plan all arm is five times fewer backend switches (65 against 333) and it
# segfaults on the first forward, so this script walks the op class mask from the cheapest
# difference to the full mask, two steps per probe, and stops at the first mask that dies.
# If the mask without the 2x2 rotation matmuls survives, the same gate call goes on with the
# production step count for that mask, so speed and frame hashes come from the same hold.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}
SEED="${SEED:-1234}"
FULL_MASK="${FULL_MASK:-0xff}"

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
for i in $(seq 1 6); do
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
LIB=$(ls "${BUILD}"/ggml/src/ggml-hexagon/libggml-htp-v*.so 2>/dev/null | head -1)
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"
check "${BUILD}/bin/llama-oasis" "${DEST}/llama-oasis"
adb push "$(win "${LIB}")" "${DEST}/libggml-htp-v81.so" >/dev/null
check "${LIB}" "${DEST}/libggml-htp-v81.so"
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf" \
         "${DEV}/refs/f8/actions.bin" "${DEV}/refs/f8/latent_f00.bin"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done

CLOCK="${OUT}/w7probe.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    r=$(adb shell "for p in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} s ${r}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

# $1 mask, $2 steps, $3 frames
probe() {
  local mask=$1 steps=$2 frames=$3
  local tag="probe${mask}s${steps}"
  adb shell "rm -rf ${DEV}/out/w7${tag}"
  echo "== probe mask ${mask} steps ${steps} frames ${frames} at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_PLAN=${mask} timeout 5400 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${frames} --steps ${steps} --seed ${SEED} --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w7${tag}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w7${tag}.log"
  local rc=${PIPESTATUS[0]}
  echo "== probe mask ${mask} rc ${rc} at $(date +%H:%M:%S) mem $(mem)"
  grep -E "^(oasis: htp|window|PASS|FAIL|f0[0-9])" "${OUT}/w7${tag}.log" | head -8
  echo "== frames ${mask} $(adb shell "md5sum ${DEV}/out/w7${tag}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  echo "== tail ${mask} $(tail -3 "${OUT}/w7${tag}.log" | tr '\n' ' ')"
  adb shell "rm -rf ${DEV}/out/w7${tag}" >/dev/null 2>&1
  return ${rc}
}

survivor=""
probe 0x1ff 2 2 && echo "== 0x1ff did not reproduce the crash"
sleep 20
if probe 0xff 2 2; then
  echo "== 0xff survived: the 2x2 rotation matmuls are the crash"
  survivor=0xff
else
  echo "== 0xff died too, bisecting the classes"
  # bit 7 holds only the attention nodes, which the DSP rejects, so it is not a candidate
  for mask in 0xfd 0xfb 0xf7 0xef 0xdf 0xbf; do
    if probe "${mask}" 2 2; then
      echo "== mask ${mask} survived"
      survivor=${mask}
      break
    fi
    echo "== mask ${mask} died"
    sleep 15
  done
fi

if [ -n "${survivor}" ]; then
  probe "${survivor}" 100 2 || echo "== production length run for ${survivor} failed"
  sleep 30
  probe 0 100 2 || echo "== baseline repeat failed"
fi

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "== done"
