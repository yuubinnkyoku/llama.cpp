#!/usr/bin/env bash
# W3 task B stage 2: production A/B/A/B on one gate run. Two 100 step frames per run, with
# the matmul gate off, on, on, off. The two "on" runs double as the self consistency pair.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w3}"
DEV=/data/local/tmp/oasis
STEPS="${STEPS:-100}"
# the frame reference is a 100 step run, so it only applies to a 100 step frame
FRAME_REF=""
[ "${STEPS}" = "100" ] && FRAME_REF="--frame-ref ${DEV}/refs/steps100"
# the DSP profile prints a line per op, so keep it for the short runs only
DSP_PROFILE=""
[ "${STEPS}" -le 16 ] && DSP_PROFILE="GGML_HEXAGON_PROFILE=1"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "settings put system screen_off_timeout 1800000" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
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

echo "== deployed binary"
WANT_BIN=8ee8232ca682fb6cd50a122c945e44db
WANT_SKEL=05240d4d52ad79b23948c9f703c86b3d
GOT=$(adb shell "md5sum ${DEV}/htp/llama-oasis ${DEV}/htp/libggml-htp-v81.so" | tr -d '\r')
echo "${GOT}"
echo "${GOT}" | grep -q "${WANT_BIN}" || { echo "deployed binary is not the W3 clean build"; exit 5; }
echo "${GOT}" | grep -q "${WANT_SKEL}" || { echo "deployed skel is not the W3 clean build"; exit 5; }

( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    pr=$(adb shell "for p in \$(pidof llama-oasis); do grep VmRSS /proc/\$p/status; done" 2>/dev/null | tr -d '' | awk '{print $2}')
    vs=$(adb shell "for p in \$(pidof llama-oasis); do grep VmSwap /proc/\$p/status; done" 2>/dev/null | tr -d '' | awk '{print $2}')
    echo "${ts} r ${pr}"
    echo "${ts} s ${vs}"
    sleep 1
  done ) > "${OUT}/w3b.clock.txt" 2>&1 &
SAMP=$!

step() {  # $1=tag $2=gate value
  local tag=$1 gate=$2
  local SPLIT_ENV="GGML_SCHED_SPLIT_TIMING=100 ${DSP_PROFILE}"
  [ "${gate}" = "0" ] && SPLIT_ENV=""
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  echo "== wake $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '')"
  adb shell "rm -rf ${DEV}/out/w3b_${tag}"
  echo "== run ${tag} gate=${gate} at $(date +%H:%M:%S)"
  adb shell "cd ${DEV}/htp && ADSP_LIBRARY_PATH=${DEV}/htp OASIS_THREADS=8 GGML_OASIS_HTP_MM=${gate} ${SPLIT_ENV} ${TO} ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --rollout --dit-parity ${DEV}/refs/steps100 --frames 2 --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w3b_${tag}/frames ${FRAME_REF}" 2>&1 | tr -d '\r' > "${OUT}/w3b-${tag}.log"
  echo "== run ${tag} rc ${PIPESTATUS[0]} at $(date +%H:%M:%S)"
  grep -E "^(threads|htp|frame|window|f0|f1|PASS|FAIL)" "${OUT}/w3b-${tag}.log" | head -20
  sleep 30
}

step a1 0
step b1 1
step b2 1
step a2 0

kill ${SAMP} 2>/dev/null
wait ${SAMP} 2>/dev/null

echo "== clock min per sampled cpu (kHz)"
awk '$2=="f" {for(i=3;i<=6;i++){ if($i ~ /^[0-9]+$/ && (m[i]==""||$i+0<m[i])) m[i]=$i+0 }} END {for(i=3;i<=6;i++) if(m[i]!="") printf "%d ", m[i]; print ""}' "${OUT}/w3b.clock.txt"
echo "== mem min (kB)"
awk '$2=="m" { if(mm==""||$3+0<mm) mm=$3+0 } END {print mm}' "${OUT}/w3b.clock.txt"
echo "== rss max / swap max (kB)"
awk '$2=="r" { if(r<$3) r=$3 } END {print r+0}' "${OUT}/w3b.clock.txt"
awk '$2=="s" { if(s<$3) s=$3 } END {print s+0}' "${OUT}/w3b.clock.txt"

echo "== frame hashes per run"
for t in a1 b1 b2 a2; do
  echo "-- ${t}"
  adb shell "ls ${DEV}/out/w3b_${t}/frames | tr -d '\r' | tr '\n' ' '; echo; md5sum ${DEV}/out/w3b_${t}/frames/*.bin | tr -d '\r'" | head -6
done

echo "== pull the htp frames"
adb pull ${DEV}/out/w3b_b1/frames $(cygpath -m "${OUT}/dev-w3b-b1") 2>&1 | tail -1
adb pull ${DEV}/out/w3b_b2/frames $(cygpath -m "${OUT}/dev-w3b-b2") 2>&1 | tail -1

echo "== procs"
adb shell "ps -A | grep -c llama-oasis" | tr -d '\r'
bash /d/npu-gate/gate.sh status
