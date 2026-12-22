#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w5.1-paired-results-20261222
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
PROBE=/data/local/tmp/llada/bin/llada-token-probe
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
probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${PROBE}" | awk '{print $1}' | tr -d '\r')"
echo "probe_sha=${probe_sha}"
if [ "${probe_sha}" != "00151e7b88c1696e296f2dacb2f1123984942fe13532dcf1f600a52c4a7e5229" ]; then
    echo "FATAL: unexpected probe sha" >&2
    exit 92
fi

# Round 1: off then k5 for each prompt. Round 2: k5 then off (counterbalanced).
for id in "${IDS[@]}"; do
    for arm in off k5; do
        tag="w51_20261222_r1_${arm}_${id}"
        echo "=== ${tag} round=1 prompt=${id} arm=${arm} ngl=33 steps=160 ub=160 ctx=192 ==="
        if [ "${arm}" = "k5" ]; then
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop --diffusion-step-early-stop 5"
        else
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop"
        fi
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
for id in "${IDS[@]}"; do
    for arm in k5 off; do
        tag="w51_20261222_r2_${arm}_${id}"
        echo "=== ${tag} round=2 prompt=${id} arm=${arm} ngl=33 steps=160 ub=160 ctx=192 ==="
        if [ "${arm}" = "k5" ]; then
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop --diffusion-step-early-stop 5"
        else
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${MODEL} CTX=192 sh /data/local/tmp/llada/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop"
        fi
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
