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
echo "--- df all"
"${ADB}" -s "${SERIAL}" shell 'df -h 2>&1'
echo "--- data/local/tmp entries"
"${ADB}" -s "${SERIAL}" shell 'ls -la /data/local/tmp 2>&1'
echo "--- data/local/tmp top du"
"${ADB}" -s "${SERIAL}" shell 'du -sh /data/local/tmp/* 2>&1'
echo "--- storage roots"
"${ADB}" -s "${SERIAL}" shell 'ls -ld /storage/* /mnt/* /sdcard 2>&1; ls -la /storage/emulated/0 2>&1 | head -20'
echo "--- writable filesystems with large space"
"${ADB}" -s "${SERIAL}" shell 'for d in /data /data/local/tmp /storage/emulated/0 /tmp /dev /mnt /sdcard; do echo -n "$d "; df -h "$d" 2>&1 | tail -1; done'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
