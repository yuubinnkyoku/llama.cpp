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
echo "--- devices before connect"
"${ADB}" devices -l
echo "--- try network serial"
"${ADB}" connect 192.168.55.12:5555
echo "adb_connect_rc=$?"
sleep 2
echo "--- devices after connect"
"${ADB}" devices -l
echo "--- get-state configured serial (${SERIAL})"
st2="$("${ADB}" -s "${SERIAL}" get-state 2>&1)"
rc=$?
printf '%s\n' "${st2}"
echo "get_state_rc=${rc}"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
exit "${rc}"
