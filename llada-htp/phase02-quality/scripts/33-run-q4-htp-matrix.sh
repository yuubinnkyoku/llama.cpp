#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w2-results
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q4_0.gguf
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
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'

for spb in 8 16 32; do
    steps=$((spb * 3))
    for id in "${IDS[@]}"; do
        tag="q4_s${spb}_${id}"
        echo "=== ${tag} ngl=33 steps=${steps} ub=96 prompt=${id} ==="
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=128 sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 ${steps} 96 ${id}"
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
