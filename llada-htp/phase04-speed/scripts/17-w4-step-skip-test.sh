#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w4-results
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf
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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi

for spb in 16 24; do
    steps=$((spb * 5))
    for mode in high-noise low-noise; do
        for id in "${IDS[@]}"; do
            tag="w4_skip_${mode//-/_}_s${spb}_${id}"
            echo "=== ${tag} ngl=33 steps=${steps} spb=${spb} ub=160 ctx=192 prompt=${id} skip=${mode} early_stop=off ==="
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 ${steps} 160 ${id} --diffusion-step-skip ${mode}"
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
done

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
