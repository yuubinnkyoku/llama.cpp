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
echo "--- devices"
"${ADB}" devices -l
echo "--- get-state ${SERIAL}"
st2="$("${ADB}" -s "${SERIAL}" get-state 2>&1)"
rc="$?"
printf '%s\n' "${st2}"
echo "get_state_rc=${rc}"
if [ "${rc}" -eq 0 ]; then
    echo "--- identity"
    "${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno; getprop ro.product.model; date; uptime'
    echo "--- screen/mem"
    "${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo; ls -1 /data/local/tmp/llada/models 2>/dev/null'
fi
exit "${rc}"
