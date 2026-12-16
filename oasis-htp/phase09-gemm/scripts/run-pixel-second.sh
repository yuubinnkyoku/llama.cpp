#!/usr/bin/env bash
# W9: second run of the qf32 arm, so the arm's own frame hashes can be compared with the first run.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w9}"
DEV=/data/local/tmp/oasis
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"
SERIAL="${SERIAL:-100.108.106.81:5555}"
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status

adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} GGML_HEXAGON_MM_F32_QF32=1 timeout 1800 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames 3 --steps 100 --seed 1234 --vae ${DEV}/models/oasis-vae-f32.gguf --frame-dir ${DEV}/w9-frames-qf32b --frame-ref ${DEV}/refs/frames3" 2>&1 | tr -d '\r' > "${OUT}/px-qf32b.log"
echo "rc ${PIPESTATUS[0]} end $(date +%H:%M:%S)"
grep -E "^(window |frame min|f[0-9][0-9] |PASS|FAIL)" "${OUT}/px-qf32b.log" | sed 's/  */ /g'

echo "== hashes"
echo "run1 $(adb shell "md5sum ${DEV}/w9-frames-qf32/*.bin" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
echo "run2 $(adb shell "md5sum ${DEV}/w9-frames-qf32b/*.bin" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
echo "base $(adb shell "md5sum ${DEV}/w9-frames-base/*.bin" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
