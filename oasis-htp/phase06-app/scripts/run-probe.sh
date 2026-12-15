#!/usr/bin/env bash
# W6 task B: does the slowdown belong to the app context or to the device? Run the same binary
# from adb shell, the way W5 did, for eight minutes, and watch the forward time and the clock.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w6}"
DEV=/data/local/tmp/oasis
PROBE=${DEV}/w6
BUILD="${BUILD_DIR:-/d/tmp/oasis-w6/build-android}"
MINUTES="${MINUTES:-8}"
MODEL="${MODEL:-/data/local/tmp/oasis/models/oasis-dit-f32.gguf}"
VAE="${VAE:-/data/local/tmp/oasis/models/oasis-vae-f32.gguf}"
STREAM="${STREAM:-}"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }

adb shell "mkdir -p ${PROBE}" >/dev/null
adb push "$(win "${BUILD}/bin/llama-oasis")" "${PROBE}/llama-oasis" >/dev/null
adb push "$(win "${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so")" "${PROBE}/libggml-htp-v81.so" >/dev/null
adb shell "chmod 755 ${PROBE}/llama-oasis" >/dev/null
echo "hash cli $(adb shell "md5sum ${PROBE}/llama-oasis" | tr -d '\r')"
echo "hash skel $(adb shell "md5sum ${PROBE}/libggml-htp-v81.so" | tr -d '\r')"

CLOCK="${OUT}/probe.clock.txt"
( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    b=$(adb shell "dumpsys battery | grep -E 'temperature' " | tr -d '\r' | awk '{print $2}')
    p=$(adb shell "for x in \$(pidof llama-oasis); do grep -E 'VmRSS|VmSwap' /proc/\$x/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w} temp ${b}"
    echo "${ts} p ${p}"
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

echo "== probe ${MINUTES} minutes at $(date +%H:%M:%S)"
adb shell "rm -rf ${PROBE}/frames" >/dev/null 2>&1
timeout $(( MINUTES * 60 )) bash -c "adb -s ${SERIAL} shell -t 'cd ${DEV} && ADSP_LIBRARY_PATH=${PROBE} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${PROBE}/llama-oasis --model ${MODEL} --vae ${VAE} --dit-parity ${DEV}/refs/f8 --rollout --frames 8 --steps 100 --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${PROBE}/frames --progress ${STREAM}'" 2>&1 | tr -d '\r' | tee "${OUT}/probe.log" | grep -E "^progress|^window|^image" | tail -20

kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null
adb shell "am force-stop llama-oasis" >/dev/null 2>&1
adb shell "pkill -f llama-oasis" >/dev/null 2>&1
sleep 2
echo "== summary"
awk '/^progress/ {n++; last=$0; if (n<=5 || n%50==0) print} END {print "lines", n}' "${OUT}/probe.log" | tail -12
echo "clock tail"; tail -8 "${CLOCK}" | grep -v "^$" | tail -8
awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "${CLOCK}"
bash /d/npu-gate/gate.sh status
echo "== done"
