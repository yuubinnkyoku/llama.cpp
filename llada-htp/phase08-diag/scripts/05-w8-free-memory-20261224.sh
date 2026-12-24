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
echo "--- before"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; ps -A -o PID,RSS,NAME | sort -k2 -nr | head -18'
echo "--- am kill-all (owner authorized: close the apps ourselves)"
"${ADB}" -s "${SERIAL}" shell 'am kill-all; echo am_kill_all_rc=$?'
sleep 2
echo "--- after am kill-all"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; ps -A -o PID,RSS,NAME | sort -k2 -nr | head -18'
echo "--- trim caches"
"${ADB}" -s "${SERIAL}" shell 'pm trim-caches 999G; echo trim_caches_rc=$?'
sleep 2
echo "--- mem after trim"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
