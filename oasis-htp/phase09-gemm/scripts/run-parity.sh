#!/usr/bin/env bash
# W9: the numeric gate for the qf32 accumulator, one gate call. The parity cases compare every DiT
# tensor of one forward against the f32 reference dump under the frozen thresholds, so the arm that
# changes the accumulation order has to pass the same test as the shipped one.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w9}"
DEV=/data/local/tmp/oasis
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"

mkdir -p "${OUT}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status
echo "== refs"; adb shell "ls ${DEV}/refs" | tr -d '\r' | tr '\n' ' '; echo
adb shell "ls ${DEV}/refs/T08" | tr -d '\r' | tr '\n' ' '; echo

PARROOT=""
for cand in refs/ditref refs refs/steps100; do
  [ -n "$(adb shell "ls ${DEV}/${cand}/T02 2>/dev/null" | tr -d '\r')" ] && { PARROOT="${DEV}/${cand}"; break; }
done
if [ -z "${PARROOT}" ]; then
  echo "no parity root with T02; listing candidates"
  for cand in refs/ditref refs refs/steps100; do
    echo "-- ${cand}: $(adb shell "ls ${DEV}/${cand} 2>/dev/null" | tr -d '\r' | tr '\n' ' ')"
  done
  exit 7
fi
echo "parity root ${PARROOT} contents $(adb shell "ls ${PARROOT}/T02" | tr -d '\r' | tr '\n' ' ')"

run_case() {  # $1 tag, $2 extra env, $3 cases
  local tag=$1 extra=$2 cases=$3 rc
  echo "== ${tag} cases ${cases} start $(date +%H:%M:%S) extra [${extra}]"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${BASE} ${extra} timeout 900 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${PARROOT} --cases ${cases} --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r' > "${OUT}/par-${tag}.log"
  rc=${PIPESTATUS[0]}
  echo "rc ${rc} end $(date +%H:%M:%S)"
  grep -E "^(case |max_abs|tensor |PASS|FAIL|oasis: )" "${OUT}/par-${tag}.log" | head -20
}

run_case base "" "T02,T08"
run_case qf32 "GGML_HEXAGON_MM_F32_QF32=1" "T02,T08"

echo "== summary"
for tag in base qf32; do
  echo "-- ${tag}"
  grep -E "max_abs|PASS|FAIL" "${OUT}/par-${tag}.log" | head -8
done
bash /d/npu-gate/gate.sh status
echo "== done"
