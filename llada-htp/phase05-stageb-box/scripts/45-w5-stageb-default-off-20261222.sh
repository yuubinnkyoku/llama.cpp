#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w5-stageb-results-20261222
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
TAG=w5_20261222_stageb_default_off_math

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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
echo "=== ${TAG} default off; new binary, no step-early-stop and no early-stop ==="
timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${TAG} 33 160 160 math"
rc=$?
echo "run_rc=${rc}"
"${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}.json" "${RESULT_DIR}/${TAG}.json"
"${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}.log" "${RESULT_DIR}/${TAG}.log"
"${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}.metrics.txt" "${RESULT_DIR}/${TAG}.metrics.txt"
exit "${rc}"
