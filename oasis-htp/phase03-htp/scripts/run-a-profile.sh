#!/usr/bin/env bash
# W3 task A: per op breakdown of one production frame on the device CPU.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w3}"
DEV=/data/local/tmp/oasis
BIN="${BUILD_DIR:-${ROOT_W}/build-w2-android}/bin/llama-oasis"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon usb" >/dev/null 2>&1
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

# deploy the binary for this run only
adb push "${BIN}" "${DEV}/bin/llama-oasis.new" >/dev/null 2>&1
adb shell "chmod 755 ${DEV}/bin/llama-oasis.new"
H=$(md5sum "${BIN}" | cut -d' ' -f1)
D=$(adb shell "md5sum ${DEV}/bin/llama-oasis.new" | tr -d '\r' | cut -d' ' -f1)
echo "push md5 host ${H} device ${D}"
if [ "${H}" != "${D}" ]; then echo "md5 mismatch"; exit 5; fi
adb shell "mv ${DEV}/bin/llama-oasis.new ${DEV}/bin/llama-oasis"

adb shell "rm -rf ${DEV}/out/w3a; mkdir -p ${DEV}/out/w3a/frames"
echo "== models"
adb shell "ls -la ${DEV}/models | tr -d '\r'"
echo "== refs"
adb shell "ls ${DEV}/refs | tr -d '\r' | tr '\n' ' '; echo"

# clock and memory trace, 1 s interval
( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    pr=$(adb shell "for p in \$(pidof llama-oasis); do grep VmRSS /proc/\$p/status; done" 2>/dev/null | tr -d '' | awk '{print $2}')
    vs=$(adb shell "for p in \$(pidof llama-oasis); do grep VmSwap /proc/\$p/status; done" 2>/dev/null | tr -d '' | awk '{print $2}')
    echo "${ts} r ${pr}"
    echo "${ts} s ${vs}"
    sleep 1
  done ) > "${OUT}/w3a.clock.txt" 2>&1 &
SAMP=$!

echo "== run"
adb shell "OASIS_THREADS=8 ${TO} ${DEV}/bin/llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --rollout --dit-parity ${DEV}/refs/steps100 --frames 2 --steps 100 --seed 1234 --rel 3e-4 --cos 0.999999 --op-profile --frame-dir ${DEV}/out/w3a/frames --frame-ref ${DEV}/refs/steps100" 2>&1 | tr -d '\r' > "${OUT}/w3a-device.log"
RC=${PIPESTATUS[0]}

kill ${SAMP} 2>/dev/null
wait ${SAMP} 2>/dev/null

echo "== device rc ${RC}"
grep -E "^(threads|frame|window|oasis-profile|f0|f1|PASS|FAIL)" "${OUT}/w3a-device.log" | head -80
echo "== clock min per sampled cpu (kHz)"
awk '$2=="f" {for(i=3;i<=6;i++){ if($i ~ /^[0-9]+$/ && (m[i]==""||$i+0<m[i])) m[i]=$i+0 }} END {for(i=3;i<=6;i++) if(m[i]!="") printf "%d ", m[i]; print ""}' "${OUT}/w3a.clock.txt"
echo "== mem min (kB)"
awk '$2=="m" { if(mm==""||$3+0<mm) mm=$3+0 } END {print mm}' "${OUT}/w3a.clock.txt"
echo "== rss max / swap max (kB)"
awk '$2=="r" { if(r<$3) r=$3 } END {print r+0}' "${OUT}/w3a.clock.txt"
awk '$2=="s" { if(s<$3) s=$3 } END {print s+0}' "${OUT}/w3a.clock.txt"

echo "== pull frames"
adb pull ${DEV}/out/w3a/frames $(cygpath -m "${OUT}/dev-w3a") 2>&1 | tail -1
echo "== procs"
adb shell "ps -A | grep -c llama-oasis" | tr -d '\r'
echo "== gate status"
bash /d/npu-gate/gate.sh status
