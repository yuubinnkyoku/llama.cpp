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

echo "--- wake screen for follow-up"
"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP'
"${ADB}" -s "${SERIAL}" shell 'wm dismiss-keyguard'
"${ADB}" -s "${SERIAL}" shell 'svc power stayon true'
"${ADB}" -s "${SERIAL}" shell 'settings put system screen_off_timeout 1800000'
sleep 1
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'

run_one() {
    tag="$1"
    prompt="$2"
    steps="$3"
    ub="$4"
    echo "=== followup ${tag} prompt=${prompt} steps=${steps} ub=${ub} ngl=33 ==="
    timeout 1800s "${ADB}" -s "${SERIAL}" shell "sh ${ROOT}/bin/run-probe-device.sh ${tag} 33 ${steps} ${ub} ${prompt}"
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

run_one followup_math64_s8_repeat math 24 96 || exit $?
sleep 5
run_one followup_math64_s16 math 48 96 || exit $?
sleep 5
run_one followup_chat64_s8_repeat chat 24 96 || exit $?
sleep 5
run_one followup_chat64_s16 chat 48 96 || exit $?

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
