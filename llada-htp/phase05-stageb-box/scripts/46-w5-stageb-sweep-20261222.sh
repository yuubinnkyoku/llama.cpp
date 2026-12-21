#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
K="${1:?k is required}"
REPS="${2:-2}"
START_REP="${3:-1}"
RESULT_DIR=D:/llada-w0/device/w5-stageb-results-20261222
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi

for rep in $(seq "${START_REP}" "${REPS}"); do
    for id in "${IDS[@]}"; do
        tag="w5_20261222_stageb_k${K}_r${rep}_${id}"
        echo "=== ${tag} ngl=33 steps=160 ub=160 ctx=192 prompt=${id} early_stop=on step_early_stop=${K} ==="
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop --diffusion-step-early-stop ${K}"
        rc=$?
        echo "run_rc=${rc}"
        "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.json" "${RESULT_DIR}/${tag}.json"
        "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.log" "${RESULT_DIR}/${tag}.log"
        "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${tag}.metrics.txt" "${RESULT_DIR}/${tag}.metrics.txt"
        if [ "${rc}" -ne 0 ]; then
            echo "FATAL: ${tag} returned rc=${rc}" >&2
            exit "${rc}"
        fi
        sleep 2
    done
done
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
