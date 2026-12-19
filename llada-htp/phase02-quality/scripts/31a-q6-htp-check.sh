#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w2-results
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf
TAG=q6_math32_check

mkdir -p "${RESULT_DIR}"

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

"${ADB}" start-server
echo "adb_start_server_rc=$?"

"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=128 GGML_SCHED_DEBUG=2 sh ${ROOT}/bin/run-probe-device.sh ${TAG} 33 16 64 math -v"
rc=$?
echo "q6_check_rc=${rc}"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.json" "${RESULT_DIR}/${TAG}.json"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.log" "${RESULT_DIR}/${TAG}.log"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.metrics.txt" "${RESULT_DIR}/${TAG}.metrics.txt"

echo "--- offload/split lines"
grep -E 'offloaded .* layers|sched_reserve: graph|## SPLIT' "${RESULT_DIR}/${TAG}.log" | head -n 80
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
exit "${rc}"
