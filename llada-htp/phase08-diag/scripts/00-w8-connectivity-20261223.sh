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
echo "adb_start_server_rc=$?"
echo "configured_serial=${SERIAL}"
echo "--- devices before connect"
"${ADB}" devices -l
echo "--- adb connect"
"${ADB}" connect "${SERIAL}"
echo "adb_connect_rc=$?"
sleep 2
echo "--- devices after connect"
"${ADB}" devices -l
state="$("${ADB}" -s "${SERIAL}" get-state 2>&1 | tr -d '\r')"
rc=$?
echo "get_state=${state}"
echo "get_state_rc=${rc}"
if [ "${rc}" -eq 0 ]; then
    echo "--- identity"
    "${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno; getprop ro.product.model; date; uptime'
    echo "--- gate status after"
    bash /d/npu-gate/gate.sh status
fi
exit "${rc}"
