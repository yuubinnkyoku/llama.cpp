#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
"${ADB}" start-server
echo "serial=${SERIAL}"
"${ADB}" devices -l
echo "--- disconnect"
"${ADB}" disconnect "${SERIAL}" 2>&1
sleep 1
echo "--- connect"
"${ADB}" connect "${SERIAL}" 2>&1
sleep 3
"${ADB}" devices -l
echo "--- state"
"${ADB}" -s "${SERIAL}" get-state 2>&1
echo "state_rc=$?"
"${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno; getprop ro.product.model; date; uptime' 2>&1
echo "shell_rc=$?"
