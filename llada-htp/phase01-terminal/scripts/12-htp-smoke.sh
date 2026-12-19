#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w1-results
TAG=htp33_smoke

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

"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
echo "--- HTP smoke: ngl=33, debug env=GGML_SCHED_DEBUG=2"
timeout 1200s "${ADB}" -s "${SERIAL}" shell "GGML_SCHED_DEBUG=2 sh ${ROOT}/bin/run-probe-device.sh ${TAG} 33 16 64 math"
rc=$?
echo "smoke_rc=${rc}"
if [ "${rc}" -eq 124 ]; then
    echo "FATAL: smoke timed out"
    pids="$("${ADB}" -s "${SERIAL}" shell "ps -A | grep llada-token-probe | awk '{print \$1}'")"
    echo "stuck_pids=${pids}"
    for p in ${pids}; do
        "${ADB}" -s "${SERIAL}" shell "kill -9 ${p}" || true
    done
    exit 124
fi

"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.json" "${RESULT_DIR}/${TAG}.json"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.log" "${RESULT_DIR}/${TAG}.log"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${TAG}.metrics.txt" "${RESULT_DIR}/${TAG}.metrics.txt"

exit "${rc}"
