#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w1-results
TAG=followup_math64_ngl32_verbose

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
timeout 1800s "${ADB}" -s "${SERIAL}" shell "GGML_SCHED_DEBUG=2 sh ${ROOT}/bin/run-probe-device.sh ${TAG} 32 24 96 math -v"
rc=$?
echo "verbose_ngl32_rc=${rc}"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.json" "${RESULT_DIR}/${TAG}.json"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.log" "${RESULT_DIR}/${TAG}.log"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.metrics.txt" "${RESULT_DIR}/${TAG}.metrics.txt"

echo "--- split log samples"
grep -i -E 'offload|sched_reserve: graph:|^## SPLIT|\\[ CPU' "${RESULT_DIR}/${TAG}.log" | head -n 60
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
exit "${rc}"
