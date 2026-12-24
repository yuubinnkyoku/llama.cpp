#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w8-diag-20261223
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
TAG=w8_20261224_diag_math_nosample

mkdir -p "${RESULT_DIR}"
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
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91

echo "GATE_STATUS_RUN_BEGIN tag=${TAG}"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_RUN_END tag=${TAG}"
echo "=== ${TAG} no-sampler control"
timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${TAG} 33 160 160 math --diffusion-early-stop"
rc=$?
echo "run_rc=${rc}"
for suffix in json log metrics.txt; do
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}.${suffix}" "${RESULT_DIR}/${TAG}.${suffix}"
done
echo "GATE_STATUS_RUN_AFTER_BEGIN tag=${TAG}"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_RUN_AFTER_END tag=${TAG}"
if [ "${rc}" -ne 0 ]; then
    echo "FATAL: ${TAG} returned rc=${rc}" >&2
    exit "${rc}"
fi
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
