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
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91
echo "--- df"
"${ADB}" -s "${SERIAL}" shell 'df -h /data /data/local/tmp /data/user/0 2>&1'
echo "--- llada top sizes"
"${ADB}" -s "${SERIAL}" shell 'du -sh /data/local/tmp/llada/* 2>&1; du -sh /data/local/tmp/llada/results 2>&1 | tail -1'
echo "--- models"
"${ADB}" -s "${SERIAL}" shell 'ls -lh /data/local/tmp/llada/models 2>&1'
echo "--- results top20 by size"
"${ADB}" -s "${SERIAL}" shell 'ls -lS /data/local/tmp/llada/results 2>/dev/null | head -25'
echo "--- maybe other large dirs under /data/local/tmp"
"${ADB}" -s "${SERIAL}" shell 'du -x -h --max-depth=2 /data/local/tmp 2>/dev/null | sort -h | tail -30'
echo "--- final gate status"
bash /d/npu-gate/gate.sh status
