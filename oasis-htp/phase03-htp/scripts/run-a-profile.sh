#!/usr/bin/env bash
# W3 task A: per op breakdown of one production frame on the device CPU. The CPU backend
# times each node in place (GGML_CPU_OP_TIMING), so the graph keeps its fusion and its
# thread pool. A plain run of the same shape follows in the same window as the control.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w3}"
DEV=/data/local/tmp/oasis
BIN="${BUILD_DIR:-${ROOT_W}/build-w2-android}/bin/llama-oasis"

mkdir -p "${OUT}"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "settings put system screen_off_timeout 1800000" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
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

echo "screen $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '\r')"
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "hostbin $(md5sum "${BIN}" | cut -d' ' -f1) $(stat -c%s "${BIN}") bytes"

adb push "${BIN}" "${DEV}/bin/llama-oasis.new" >/dev/null 2>&1
adb shell "chmod 755 ${DEV}/bin/llama-oasis.new"
H=$(md5sum "${BIN}" | cut -d' ' -f1)
D=$(adb shell "md5sum ${DEV}/bin/llama-oasis.new" | tr -d '\r' | cut -d' ' -f1)
echo "push md5 host ${H} device ${D}"
if [ "${H}" != "${D}" ]; then echo "md5 mismatch"; exit 5; fi
adb shell "mv ${DEV}/bin/llama-oasis.new ${DEV}/bin/llama-oasis"

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    sleep 1
  done ) > "${OUT}/w3a.clock.txt" 2>&1 &
SAMP=$!

# tag, threads, steps, extra flags
frame() {
  local tag=$1 nthr=$2 steps=$3 extra=$4
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  echo "== wake $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '\r')"
  adb shell "rm -rf ${DEV}/out/w3a_${tag}; mkdir -p ${DEV}/out/w3a_${tag}/frames"
  echo "== run ${tag} threads ${nthr} steps ${steps} at $(date +%H:%M:%S)"
  adb shell "OASIS_THREADS=${nthr} ${TO} ${DEV}/bin/llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --rollout --dit-parity ${DEV}/refs/steps100 --frames 2 --steps ${steps} --seed 1234 --frame-dir ${DEV}/out/w3a_${tag}/frames ${extra}" 2>&1 | tr -d '\r' > "${OUT}/w3a-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|frame|window|f0)" "${OUT}/w3a-${tag}.log"
  # last timing block of the run, plus its totals
  awk '/^ggml-cpu-op-timing graphs/ {n=NR} {L[NR]=$0} END {for (i=n;i<=NR && i>0;i++) if (L[i] != "") print L[i]}' "${OUT}/w3a-${tag}.log" | head -20
}

frame p8 8 8 "--op-profile"
frame b8 8 8 ""
frame p1 1 2 "--op-profile"
frame b1 1 2 ""

kill ${SAMP} 2>/dev/null
wait ${SAMP} 2>/dev/null

echo "== clock min per sampled cpu (kHz)"
awk '$2=="f" {for(i=3;i<=6;i++){ if($i ~ /^[0-9]+$/ && (m[i]==""||$i+0<m[i])) m[i]=$i+0 }} END {for(i=3;i<=6;i++) if(m[i]!="") printf "%d ", m[i]; print ""}' "${OUT}/w3a.clock.txt"
echo "== mem min (kB)"
awk '$2=="m" { if(mm==""||$3+0<mm) mm=$3+0 } END {print mm}' "${OUT}/w3a.clock.txt"

echo "== frame md5"
adb shell "md5sum ${DEV}/out/w3a_p8/frames/frame_f01.bin ${DEV}/out/w3a_b8/frames/frame_f01.bin" | tr -d '\r'
echo "== procs"
adb shell "ps -A | grep -c llama-oasis" | tr -d '\r'
echo "== gate status"
bash /d/npu-gate/gate.sh status
