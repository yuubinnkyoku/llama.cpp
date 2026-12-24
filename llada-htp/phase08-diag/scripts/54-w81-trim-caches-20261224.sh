#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"; printf '%s\n' "${st}"; echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then exit 89; fi
"${ADB}" start-server
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"; [ "${board}" = "324753221196" ] || exit 91
echo "--- df before"
"${ADB}" -s "${SERIAL}" shell 'df -h /data /data/local/tmp'
echo "--- pm trim-caches"
"${ADB}" -s "${SERIAL}" shell 'pm trim-caches 999G; echo trim_rc=$?'
sleep 2
echo "--- df after trim"
"${ADB}" -s "${SERIAL}" shell 'df -h /data /data/local/tmp; grep MemAvailable /proc/meminfo'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
