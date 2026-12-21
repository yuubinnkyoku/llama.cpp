#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w4-results
IDS=(math code chat math2 explain1 dialogue2 code2 knowledge1)
QUANTS=(IQ4_XS Q4_K_M)
if [ "$#" -gt 0 ]; then
    QUANTS=("$@")
fi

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

for q in "${QUANTS[@]}"; do
    local="D:/llada-w0/out/w4_quants/iLLaDA-8B-Instruct-${q}-run1.gguf"
    remote="${ROOT}/models/iLLaDA-8B-Instruct-${q}.gguf"
    case "${q}" in
        Q4_K_M) want=65bb22ea09efcc2c34a4e228e5edb923aa8771b5c3769f4b545be6aa7636d12b ;;
        IQ4_XS) want=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346 ;;
        *) echo "FATAL: unknown quant ${q}" >&2; exit 2 ;;
    esac
    have="$("${ADB}" -s "${SERIAL}" shell "test -f ${remote} && sha256sum ${remote} | awk '{print \$1}'" 2>/dev/null | tr -d '\r')"
    if [ "${have}" != "${want}" ]; then
        echo "--- ${q} not present with matching SHA; clearing and pushing"
        "${ADB}" -s "${SERIAL}" shell "rm -f ${ROOT}/models/*.gguf"
        "${ADB}" -s "${SERIAL}" push "${local}" "${remote}"
        rc=$?
        if [ "${rc}" -ne 0 ]; then
            echo "FATAL: push ${q} rc=${rc}" >&2
            exit "${rc}"
        fi
        "${ADB}" -s "${SERIAL}" shell "chmod 644 ${remote}"
        got="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${remote}" | awk '{print $1}' | tr -d '\r')"
        echo "quant=${q} sha=${got} want=${want}"
        if [ "${got}" != "${want}" ]; then
            echo "FATAL: ${q} sha mismatch" >&2
            exit 92
        fi
    else
        echo "--- ${q} already present with matching SHA"
    fi
    for rep in 1 2 3; do
        for id in "${IDS[@]}"; do
            tag="w4_c2_${q}_r${rep}_${id}"
            echo "=== ${tag} ngl=33 steps=160 ub=160 ctx=192 prompt=${id} quant=${q} rep=${rep} ==="
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${remote} CTX=192 sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 160 160 ${id}"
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
    if [ "${q}" != "Q4_K_M" ]; then
        "${ADB}" -s "${SERIAL}" shell "rm -f ${remote}"
    fi
done

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
