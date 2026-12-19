#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w1-results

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

echo "--- screen state before"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'

run_one() {
    tag="$1"
    ngl="$2"
    use_debug="$3"
    echo "=== run ${tag} ngl=${ngl} debug=${use_debug} prompt=math ==="
    if [ "${use_debug}" = "1" ]; then
        timeout 1200s "${ADB}" -s "${SERIAL}" shell "GGML_SCHED_DEBUG=2 sh ${ROOT}/bin/run-probe-device.sh ${tag} ${ngl} 16 64 math"
    else
        timeout 1200s "${ADB}" -s "${SERIAL}" shell "sh ${ROOT}/bin/run-probe-device.sh ${tag} ${ngl} 16 64 math"
    fi
    rc=$?
    echo "run_rc=${rc}"
    "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.json" "${RESULT_DIR}/${tag}.json"
    "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.log" "${RESULT_DIR}/${tag}.log"
    "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.metrics.txt" "${RESULT_DIR}/${tag}.metrics.txt"
    if [ "${rc}" -ne 0 ]; then
        echo "FATAL: ${tag} returned rc=${rc}" >&2
        return "${rc}"
    fi
    return 0
}

run_one aba_htp_r1 33 0 || exit $?
sleep 10
run_one aba_htp_r2 33 0 || exit $?
sleep 10
run_one aba_htp_r3 33 0 || exit $?
sleep 10
run_one aba_cpu 0 0 || exit $?
sleep 10
run_one aba_htp_r4 33 0 || exit $?

echo "--- screen state after"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
