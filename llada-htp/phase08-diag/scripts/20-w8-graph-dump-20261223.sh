#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w8-diag-20261223
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
EXPECTED_MODEL_SHA=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
EXPECTED_PROBE_SHA=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725
TAG=w8_20261223_graphdump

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
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91
probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum /data/local/tmp/llada/bin/llada-token-probe" | awk '{print $1}' | tr -d '\r')"
model_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${MODEL}" | awk '{print $1}' | tr -d '\r')"
echo "probe_sha=${probe_sha}"
echo "model_sha=${model_sha}"
[ "${probe_sha}" = "${EXPECTED_PROBE_SHA}" ] || exit 92
[ "${model_sha}" = "${EXPECTED_MODEL_SHA}" ] || exit 93

echo "GATE_STATUS_RUN_BEGIN tag=${TAG}"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_RUN_END tag=${TAG}"
echo "=== ${TAG} GGML_SCHED_DEBUG=2 GGML_HEXAGON_VERBOSE=1 --verbose"
timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 GGML_SCHED_DEBUG=2 GGML_HEXAGON_VERBOSE=1 sh /data/local/tmp/llada/bin/run-probe-device.sh ${TAG} 33 160 160 math --diffusion-early-stop --verbose"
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
