#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"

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
echo "--- IMEs"
"${ADB}" -s "${SERIAL}" shell 'ime list -a -s'
echo "--- current IME"
"${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method'
echo "--- cmd clipboard help"
"${ADB}" -s "${SERIAL}" shell 'cmd clipboard help 2>&1 | head -20'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
