#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
R="${1:?refresh interval R is required}"
RESULT_DIR=D:/llada-w0/device/w7-paired-results-20261222
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
PROBE=/data/local/tmp/llada/bin/llada-token-probe
EXPECTED_MODEL_SHA=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
EXPECTED_PROBE_SHA=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725
IDS=(math code chat math2 explain1 dialogue2 code2 knowledge1)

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
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
if [ "${board}" != "324753221196" ]; then
    echo "FATAL: unexpected board serial ${board}" >&2
    exit 91
fi
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${PROBE}" | awk '{print $1}' | tr -d '\r')"
echo "probe_sha=${probe_sha}"
if [ "${probe_sha}" != "${EXPECTED_PROBE_SHA}" ]; then
    echo "FATAL: unexpected probe sha" >&2
    exit 92
fi
model_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${MODEL}" | awk '{print $1}' | tr -d '\r')"
echo "model_sha=${model_sha}"
if [ "${model_sha}" != "${EXPECTED_MODEL_SHA}" ]; then
    echo "FATAL: unexpected model sha" >&2
    exit 93
fi

snapshot() {
    echo "GATE_STATUS_RUN_BEGIN tag=$1"
    bash /d/npu-gate/gate.sh status
    echo "GATE_STATUS_RUN_END tag=$1"
}

run_one() {
    local tag="$1"
    local arm="$2"
    local prompt="$3"
    snapshot "${tag}"
    echo "=== ${tag} round=${ROUND} prompt=${prompt} arm=${arm} R=${R} ==="
    if [ "${arm}" = "on" ]; then
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${prompt} --diffusion-early-stop --diffusion-prefix-cache --diffusion-cache-refresh ${R}"
    else
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${prompt} --diffusion-early-stop"
    fi
    local rc=$?
    echo "run_rc=${rc}"
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.json" "${RESULT_DIR}/${tag}.json"
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.log" "${RESULT_DIR}/${tag}.log"
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.metrics.txt" "${RESULT_DIR}/${tag}.metrics.txt"
    snapshot "${tag}_after"
    if [ "${rc}" -ne 0 ]; then
        echo "FATAL: ${tag} returned rc=${rc}" >&2
        exit "${rc}"
    fi
    sleep 2
}

# Round 1: off then on; round 2: on then off (counterbalanced).
for ROUND in 1 2; do
    for PROMPT in "${IDS[@]}"; do
        if [ "${ROUND}" -eq 1 ]; then
            run_one "w7_20261222_s_r${R}_rr${ROUND}_off_${PROMPT}" off "${PROMPT}"
            run_one "w7_20261222_s_r${R}_rr${ROUND}_on_${PROMPT}" on "${PROMPT}"
        else
            run_one "w7_20261222_s_r${R}_rr${ROUND}_on_${PROMPT}" on "${PROMPT}"
            run_one "w7_20261222_s_r${R}_rr${ROUND}_off_${PROMPT}" off "${PROMPT}"
        fi
    done
done

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
