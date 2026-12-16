#!/usr/bin/env bash
# W9: the pixel gate for the qf32 accumulator, one gate call. Three frames at 100 steps with the VAE
# on, compared against the f32 reference frames under the frozen 60 dB bar, once for the shipped
# kernel and once for the prototype. The tensor level dump in refs/ditref fails for both arms, so it
# cannot be the gate today; the report says so.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w9}"
DEV=/data/local/tmp/oasis
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"
FRAMES="${FRAMES:-3}"
STEPS="${STEPS:-100}"

mkdir -p "${OUT}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} frames ${FRAMES} steps ${STEPS} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status
echo "== refs $(adb shell "ls ${DEV}/refs/frames3" | tr -d '\r' | tr '\n' ' ')"

run_arm() {  # $1 tag, $2 extra env
  local tag=$1 extra=$2 rc
  echo "== ${tag} start $(date +%H:%M:%S) extra [${extra}]"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} ${extra} timeout 1800 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --vae ${DEV}/models/oasis-vae-f32.gguf --frame-dir ${DEV}/w9-frames-${tag} --frame-ref ${DEV}/refs/frames3 --progress" 2>&1 | tr -d '\r' > "${OUT}/px-${tag}.log"
  rc=${PIPESTATUS[0]}
  echo "rc ${rc} end $(date +%H:%M:%S)"
  grep -E "^(window |f[0-9][0-9] +|frame |PASS|FAIL|oasis: )" "${OUT}/px-${tag}.log" | head -24
}

run_arm base ""
run_arm qf32 "GGML_HEXAGON_MM_F32_QF32=1"

echo "== summary"
for tag in base qf32; do
  echo "-- ${tag}"
  grep -E "^(f[0-9][0-9] +|frame +min)" "${OUT}/px-${tag}.log" | head -6
done
bash /d/npu-gate/gate.sh status
echo "== done"
