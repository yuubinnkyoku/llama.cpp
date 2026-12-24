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
echo "--- before cleanup"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; ls -lh /tmp/iLLaDA-8B-Instruct-IQ3_S.gguf 2>&1; df -h /tmp'
"${ADB}" -s "${SERIAL}" shell 'ls -l /data/local/tmp/llada/results/w81_20261224_pair1_iq3s_clock* /data/local/tmp/llada/results/w81_20261224_pair1_iq4xs_clock* 2>&1 | head -20'
"${ADB}" -s "${SERIAL}" shell 'rm -f /tmp/iLLaDA-8B-Instruct-IQ3_S.gguf; sync; echo rm_rc=$?'
echo "--- after cleanup"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; df -h /tmp; ls -l /tmp/iLLaDA-8B-Instruct-IQ3_S.gguf 2>&1'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
