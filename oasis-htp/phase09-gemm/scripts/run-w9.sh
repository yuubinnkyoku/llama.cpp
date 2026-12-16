#!/usr/bin/env bash
# W9: the PMU ledger and the qf32 prototype in one gate call. Five arms, seven forwards each, one
# per window from T=2 to T=8, VAE off, one denoise step, parity case at the end of every arm.
# Arm p carries the PMU counters, arms a1 and a2 are the shipped kernel, arms b1 and b2 the qf32
# accumulator. Both kernels are in the same binary and skel, so an arm flips one env value.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w9}"
BUILD="${BUILD_DIR:-/d/tmp/oasis-w8/build-android}"
DEV=/data/local/tmp/oasis
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-1}"
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
echo "serial ${SERIAL} frames ${FRAMES} steps ${STEPS} at $(date +%H:%M:%S)"

keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
wake_state() {
  adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'
}
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT

keep_awake
for i in $(seq 1 10); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "uptime start $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status
echo "== thermal status $(adb shell "dumpsys thermalservice 2>/dev/null | grep -m1 'Thermal Status'" | tr -d '
')"
echo "== last app exits"
adb shell "dumpsys activity exit-info com.box.gallery.qwen4 2>/dev/null | grep -E 'timestamp|description' | head -6" | tr -d '
'

adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEV}/llama-oasis" >/dev/null
adb push "$(win "${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so")" "${DEV}/libggml-htp-v81.so" >/dev/null
adb shell "chmod 755 ${DEV}/llama-oasis"
echo "bin local $(md5sum "${BUILD}/bin/llama-oasis" | awk '{print $1}') device $(adb shell "md5sum ${DEV}/llama-oasis" | tr -d '\r' | awk '{print $1}')"
echo "skel local $(md5sum "${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so" | awk '{print $1}') device $(adb shell "md5sum ${DEV}/libggml-htp-v81.so" | tr -d '\r' | awk '{print $1}')"
echo "model $(adb shell "stat -c %s ${DEV}/models/oasis-dit-f32.gguf 2>/dev/null" | tr -d '\r') refs $(adb shell "ls ${DEV}/refs/f8 2>/dev/null" | tr -d '\r' | tr '\n' ' ')"

CLOCK="${OUT}/profile.clock.txt"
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

run_arm() {  # $1 tag, $2 extra env
  local tag=$1 extra=$2 rc
  local started
  started=$(date +%H:%M:%S)
  echo "== arm ${tag} start ${started} extra [${extra}] mem $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} ${extra} timeout 1800 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/w9-${tag}.log"
  rc=${PIPESTATUS[0]}
  echo "== arm ${tag} rc ${rc} end $(date +%H:%M:%S) bytes $(stat -c %s "${OUT}/w9-${tag}.log")"
  grep -E "^(window |oasis: htp|ggml-hex: HTP0 hwinfo|ggml-hex: Profiling|PASS|FAIL|max_abs)" "${OUT}/w9-${tag}.log"
  echo "== arm ${tag} profile-op lines $(grep -c 'profile-op ' "${OUT}/w9-${tag}.log")"
}

run_arm p  "GGML_HEXAGON_PROFILE=2"
run_arm a1 ""
run_arm b1 "GGML_HEXAGON_MM_F32_QF32=1"
run_arm a2 ""
run_arm b2 "GGML_HEXAGON_MM_F32_QF32=1"

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null

echo "== summary"
for tag in p a1 b1 a2 b2; do
  echo "-- ${tag}"
  grep -E "^window " "${OUT}/w9-${tag}.log" | sed 's/  */ /g'
done
echo "== memory"
awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "${CLOCK}"
awk '$2=="s" {for (i=3;i<=NF;i++) if ($i ~ /^VmSwap=/) {v=$i; sub("VmSwap=","",v); if (v+0>mx) mx=v+0}} END {printf "cli VmSwap max %d kB\n", mx}' "${CLOCK}"
awk '$2=="w" {n++; if ($3=="Awake") a++} END {printf "mWakefulness Awake %d of %d samples\n", a, n}' "${CLOCK}"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
