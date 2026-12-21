#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w4.1-results-20261222
LOCAL=D:/llada-w0/out/w4_quants/iLLaDA-8B-Instruct-IQ4_XS-run1.gguf
REMOTE=${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
WANT=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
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
echo "serial_arg=${SERIAL}"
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

echo "--- models before"
"${ADB}" -s "${SERIAL}" shell "ls -lh ${ROOT}/models 2>/dev/null || true; grep MemAvailable /proc/meminfo"
echo "--- remove Q4_K_M (W4 leftover)"
"${ADB}" -s "${SERIAL}" shell "rm -f ${ROOT}/models/iLLaDA-8B-Instruct-Q4_K_M.gguf; test ! -e ${ROOT}/models/iLLaDA-8B-Instruct-Q4_K_M.gguf && echo Q4_K_M_absent_after_rm || echo Q4_K_M_still_present; ls -1 ${ROOT}/models 2>/dev/null || true"

echo "--- push IQ4_XS"
"${ADB}" -s "${SERIAL}" shell "rm -f ${REMOTE}"
"${ADB}" -s "${SERIAL}" push "${LOCAL}" "${REMOTE}"
rc=$?
echo "push_rc=${rc}"
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
"${ADB}" -s "${SERIAL}" shell "chmod 644 ${REMOTE}"
got="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${REMOTE}" | awk '{print $1}' | tr -d '\r')"
echo "IQ4_XS_sha=${got}"
echo "IQ4_XS_want=${WANT}"
if [ "${got}" != "${WANT}" ]; then
    echo "FATAL: IQ4_XS sha mismatch" >&2
    exit 92
fi
echo "IQ4_XS_sha_match=PASS"
echo "--- after push memory/models"
"${ADB}" -s "${SERIAL}" shell "grep MemAvailable /proc/meminfo; ls -lh ${REMOTE}"

for id in "${IDS[@]}"; do
    for mode in off on; do
        tag="w41_20261222_${mode}_${id}"
        echo "=== ${tag} ngl=33 steps=160 ub=160 ctx=192 prompt=${id} early_stop=${mode} ==="
        if [ "${mode}" = "on" ]; then
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${REMOTE} CTX=192 sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 160 160 ${id} --diffusion-early-stop"
        else
            timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${REMOTE} CTX=192 sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 160 160 ${id}"
        fi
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

echo "--- final models (Q4_K_M must be absent, IQ4_XS present)"
"${ADB}" -s "${SERIAL}" shell "ls -lh ${ROOT}/models; grep MemAvailable /proc/meminfo"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
