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
echo "--- /tmp permissions and write test"
"${ADB}" -s "${SERIAL}" shell 'ls -ld /tmp; touch /tmp/w81_write_test && echo touch_ok || echo touch_fail; dd if=/dev/zero of=/tmp/w81_write_test bs=1048576 count=32 2>&1 | tail -2; df -h /tmp; ls -lh /tmp/w81_write_test; rm -f /tmp/w81_write_test; echo rm_rc=$?'
echo "--- memory"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; cat /proc/swaps 2>/dev/null | head -3'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
