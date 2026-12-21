#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w4-results
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf
IDS=(math code chat math2 explain1 dialogue2 code2 knowledge1)
ALGS=(0 1 2 3)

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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi

for alg in "${ALGS[@]}"; do
    for id in "${IDS[@]}"; do
        tag="w4_alg${alg}_s32_${id}"
        echo "=== ${tag} ngl=33 steps=160 spb=32 ub=160 ctx=192 prompt=${id} greedy=off algorithm=${alg} ==="
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 DIFF_ALGORITHM=${alg} sh ${ROOT}/bin/run-probe-device-alg.sh ${tag} 33 160 160 ${id}"
        rc=$?
        echo "run_rc=${rc}"
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.json" "${RESULT_DIR}/${tag}.json"
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.log" "${RESULT_DIR}/${tag}.log"
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.metrics.txt" "${RESULT_DIR}/${tag}.metrics.txt"
        if [ "${rc}" -ne 0 ]; then
            echo "FATAL: ${tag} returned rc=${rc}" >&2
            exit "${rc}"
        fi
        sleep 2
    done
done

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
