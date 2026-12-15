#!/usr/bin/env bash
# W7: the plan gives the DSP one op class more and the first forward dies inside split 0, so this
# script probes each class on its own next to the matmuls, then runs everything that survived.
# A solo class that survives two steps is added to the combined mask; if the combined mask holds at
# two steps, the same hold runs the production step count for speed and frame hashes.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w7}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
DEV=/data/local/tmp/oasis
DEST=${DEV}
SEED="${SEED:-1234}"
TRACE="${TRACE:-1}"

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
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEST}/llama-oasis" >/dev/null
adb shell "chmod 755 ${DEST}/llama-oasis"
echo "bin local $(hash_of "${BUILD}/bin/llama-oasis") device $(adb shell "md5sum ${DEST}/llama-oasis" | tr -d '\r' | awk '{print $1}')"
for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf" \
         "${DEV}/refs/f8/actions.bin" "${DEV}/refs/f8/latent_f00.bin"; do
  adb shell "test -f ${f}" || { echo "missing ${f}"; exit 5; }
done

CLOCK="${OUT}/w7bisect.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

# $1 mask, $2 steps, $3 trace (0 or 1)
probe() {
  local mask=$1 steps=$2 trace=$3
  local tag="b${mask}s${steps}"
  local tenv=""
  [ "${trace}" = 1 ] && tenv="GGML_SCHED_SPLIT_TRACE=1"
  adb shell "rm -rf ${DEV}/out/w7b${mask}"
  echo "== probe mask ${mask} steps ${steps} trace ${trace} at $(date +%H:%M:%S) mem $(mem)"
  adb shell -t "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_PLAN=${mask} ${tenv} timeout 5400 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 2 --steps ${steps} --seed ${SEED} --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w7b${mask}/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w7${tag}.log"
  local rc=${PIPESTATUS[0]}
  echo "== probe mask ${mask} rc ${rc} at $(date +%H:%M:%S)"
  grep -E "^(oasis: htp|window|PASS|FAIL|f0[0-9])" "${OUT}/w7${tag}.log" | head -6
  if [ "${rc}" != 0 ]; then
    echo "== mask ${mask} died in: $(grep '^split ' "${OUT}/w7${tag}.log" | tail -1)"
    echo "== mask ${mask} last: $(tail -2 "${OUT}/w7${tag}.log" | tr '\n' ' ')"
  else
    echo "== frames ${mask} $(adb shell "md5sum ${DEV}/out/w7b${mask}/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
    if [ "${steps}" = 100 ]; then
      mkdir -p "${OUT}/frames-b${mask}"
      for f in $(adb shell "ls ${DEV}/out/w7b${mask}/frames" | tr -d '\r'); do
        adb pull "${DEV}/out/w7b${mask}/frames/${f}" "$(win "${OUT}/frames-b${mask}/${f}")" >/dev/null
      done
      md5sum "${OUT}/frames-b${mask}"/*.bin 2>/dev/null
    fi
  fi
  adb shell "rm -rf ${DEV}/out/w7b${mask}" >/dev/null 2>&1
  return ${rc}
}

combined=1
for bit in 2 4 8 16 32 64; do
  mask=$(( 1 | bit ))
  if probe $((mask)) 2 "${TRACE}"; then
    echo "== class bit ${bit} ok"
    combined=$(( combined | bit ))
  else
    echo "== class bit ${bit} crashed"
    sleep 10
  fi
  sleep 10
done
echo "== combined mask ${combined}"

if probe $((combined)) 2 0; then
  echo "== combined survived two steps"
  sleep 30
  if probe $((combined)) 100 0; then
    echo "== combined production length done"
    sleep 30
    probe 1 100 0 || echo "== baseline repeat failed"
  fi
else
  echo "== combined crashed, the classes interact"
fi

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
peak "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(mem)"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "== done"
