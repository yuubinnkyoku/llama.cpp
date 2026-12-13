#!/usr/bin/env bash
# W4 task A3 rerun on the final build: deploy, run the sweep with the strided rotation case, then
# one short split graph run to show the model path still measures the same on this binary.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w4}"
DEV=/data/local/tmp/oasis
DEST=${DEV}/w4
BUILD="${BUILD_DIR:-D:/tmp/oasis-w3-clean/build-w3-android}"
BIN="${BUILD}/bin/llama-oasis"
SKEL="${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "settings put system screen_off_timeout 1800000" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
if adb shell "command -v timeout" 2>/dev/null | grep -q timeout; then
  TO="timeout 1200"
else
  TO=""
fi
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT

HOST_BIN=$(md5sum "${BIN}" | cut -d' ' -f1)
HOST_SKEL=$(md5sum "${SKEL}" | cut -d' ' -f1)
echo "hostbin ${HOST_BIN} $(stat -c%s "${BIN}") bytes"
adb shell "mkdir -p ${DEST}"
adb push "${BIN}"  "${DEST}/llama-oasis" >/dev/null 2>&1
adb push "${SKEL}" "${DEST}/libggml-htp-v81.so" >/dev/null 2>&1
adb shell "chmod 755 ${DEST}/llama-oasis"
GOT=$(adb shell "md5sum ${DEST}/llama-oasis ${DEST}/libggml-htp-v81.so" | tr -d '\r')
echo "${GOT}"
echo "${GOT}" | grep -q "${HOST_BIN}"  || { echo "md5 mismatch bin"; exit 5; }
echo "${GOT}" | grep -q "${HOST_SKEL}" || { echo "md5 mismatch skel"; exit 5; }
echo "mem $(adb shell 'grep MemAvailable /proc/meminfo' | tr -d '\r' | tr -s ' ')"

echo "== sweep"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 ${TO} ./llama-oasis --htp-sweep" 2>&1 | tr -d '\r' > "${OUT}/w4-sweep2.log"
echo "== sweep rc ${PIPESTATUS[0]}"
grep -cE "^sweep dispatch" "${OUT}/w4-sweep2.log" | sed 's/^/sweep dispatches /'

echo "== model path check"
adb shell "cd ${DEST} && ADSP_LIBRARY_PATH=${DEST} OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 ${TO} ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/steps100 --rollout --frames 2 --steps 4 --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/w4d_check/frames" 2>&1 | tr -d '\r' > "${OUT}/w4d-check.log"
echo "== check rc ${PIPESTATUS[0]}"
grep -E "^(threads|window|PASS|FAIL)" "${OUT}/w4d-check.log"
echo "== frames $(adb shell "md5sum ${DEV}/out/w4d_check/frames/* 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
echo "== mem end $(adb shell 'grep MemAvailable /proc/meminfo' | tr -d '\r' | tr -s ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
