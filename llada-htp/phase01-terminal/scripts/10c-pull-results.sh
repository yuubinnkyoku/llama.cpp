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

echo "--- remote results"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/results"

echo "--- pull results"
"${ADB}" -s "${SERIAL}" pull "${ROOT}/results/." "${RESULT_DIR}"
pull_rc=$?
echo "pull_rc=${pull_rc}"

echo "--- local results"
ls -l "${RESULT_DIR}"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status

exit "${pull_rc}"
