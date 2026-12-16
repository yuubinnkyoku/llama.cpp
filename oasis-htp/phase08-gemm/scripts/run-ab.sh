#!/usr/bin/env bash
# W8 task B: A/B of the f32 gemm kernel on the device, one gate call.
#
# Two binaries: BIN_A the baseline kernel, BIN_B the prototype, both built in the same tree so the
# only difference is the kernel source. Every arm is seven forwards, one per window from T=2 to
# T=8, and the numeric arm is the parity case T8 under the frozen gates.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w8}"
BIN_A="${BIN_A:?set BIN_A to the baseline binary}"
BIN_B="${BIN_B:?set BIN_B to the prototype binary}"
DEV=/data/local/tmp/oasis
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-1}"
REPS="${REPS:-2}"
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"
# The prototype is behind an env gate in the same binary, so arm b only adds these.
EXTRA_A="${EXTRA_A:-}"
EXTRA_B="${EXTRA_B:-}"
# A kernel change lives in the skel, not in the CLI, so each arm can name its own skel directory.
SKEL_A="${SKEL_A:-${DEV}}"
SKEL_B="${SKEL_B:-${DEV}}"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
mkdir -p "${OUT}"
echo "serial ${SERIAL} frames ${FRAMES} steps ${STEPS} reps ${REPS} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status

keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
wake_state() {
  adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'
}
trap restore EXIT
keep_awake
for i in $(seq 1 10); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done

if [ "${SKEL_A}" != "${DEV}" ] && [ "${SKEL_B}" != "${DEV}" ]; then
  adb shell "mkdir -p ${SKEL_A} ${SKEL_B}"
  adb push "$(win "${SKEL_A}/libggml-htp-v81.so")" "${SKEL_A}/libggml-htp-v81.so" >/dev/null
  adb push "$(win "${SKEL_B}/libggml-htp-v81.so")" "${SKEL_B}/libggml-htp-v81.so" >/dev/null
  echo "skel a $(adb shell "md5sum ${SKEL_A}/libggml-htp-v81.so" | tr -d '' | awk '{print $1}') b $(adb shell "md5sum ${SKEL_B}/libggml-htp-v81.so" | tr -d '' | awk '{print $1}')"
fi
adb push "$(win "${BIN_A}")" "${DEV}/llama-oasis-a" >/dev/null
adb push "$(win "${BIN_B}")" "${DEV}/llama-oasis-b" >/dev/null
adb shell "chmod 755 ${DEV}/llama-oasis-a ${DEV}/llama-oasis-b"
echo "a local $(md5sum "${BIN_A}" | awk '{print $1}') device $(adb shell "md5sum ${DEV}/llama-oasis-a" | tr -d '\r' | awk '{print $1}')"
echo "b local $(md5sum "${BIN_B}" | awk '{print $1}') device $(adb shell "md5sum ${DEV}/llama-oasis-b" | tr -d '\r' | awk '{print $1}')"

CLOCK="${OUT}/ab.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    if ! adb shell true >/dev/null 2>&1; then adb start-server >/dev/null 2>&1; sleep 5; continue; fi
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

echo "== numeric arm, parity case T8"
for arm in a b; do
  extra="${EXTRA_A}"; SKEL_ARM="${SKEL_A}"
  if [ "${arm}" = b ]; then extra="${EXTRA_B}"; SKEL_ARM="${SKEL_B}"; fi
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${skel} ${BASE} ${extra} timeout 900 ./llama-oasis-${arm} --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/ditref --cases T8 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/ab-num-${arm}.log"
  echo "-- ${arm} rc ${PIPESTATUS[0]}"
  grep -E "^(===|step|PASS|FAIL)" "${OUT}/ab-num-${arm}.log" | tail -6
done

run_arm() {  # $1 tag, $2 binary suffix
  local tag=$1 which=$2 rc
  local extra="${EXTRA_A}" skel="${SKEL_A}"
  if [ "${which}" = b ]; then extra="${EXTRA_B}"; skel="${SKEL_B}"; fi
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${skel} ${BASE} ${extra} timeout 1800 ./llama-oasis-${which} --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/ab-${tag}.log"
  rc=${PIPESTATUS[0]}
  echo "== arm ${tag} (${which}) rc ${rc} at $(date +%H:%M:%S)"
  grep -E "^window " "${OUT}/ab-${tag}.log" | sed 's/  */ /g'
}

for rep in $(seq 1 "${REPS}"); do
  run_arm "r${rep}a" a
  run_arm "r${rep}b" b
done

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null

echo "== per window ms per forward"
for rep in $(seq 1 "${REPS}"); do
  for arm in a b; do
    echo "-- r${rep}${arm}"
    grep -E "^window " "${OUT}/ab-r${rep}${arm}.log" | awk '{for (i=1;i<=NF;i++) if ($i ~ /ms\/forward/) print $2, $(i-1)}'
  done
done
echo "== ratios per window (b/a)"
paste <(grep -E "^window " "${OUT}/ab-r1a.log" | awk '{for (i=1;i<=NF;i++) if ($i ~ /ms\/forward/) print $(i-1)}') \
      <(grep -E "^window " "${OUT}/ab-r1b.log" | awk '{for (i=1;i<=NF;i++) if ($i ~ /ms\/forward/) print $(i-1)}') \
  | awk '{printf "%.1f %.1f %.4f\n", $1, $2, ($2>0?$1/$2:0)}'
echo "== memory"
awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "${CLOCK}"
awk '$2=="w" {n++; if ($3=="Awake") a++} END {printf "mWakefulness Awake %d of %d\n", a, n}' "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
echo "uptime end $(adb shell cat /proc/uptime | tr -d '\r')"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
