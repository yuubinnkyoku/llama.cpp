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

echo "--- state before restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
echo "--- rpcmem/dmabuf visibility check"
"${ADB}" -s "${SERIAL}" shell 'grep -Ei "rpc|dmabuf|dma-buf|ion|cma" /proc/meminfo | head -n 20'
"${ADB}" -s "${SERIAL}" shell 'ls -ld /sys/kernel/debug/dma_buf /sys/kernel/debug/dma_buf/bufinfo 2>&1; head -n 5 /sys/kernel/debug/dma_buf/bufinfo 2>&1'

echo "--- restore screen timeout and stayon setting"
"${ADB}" -s "${SERIAL}" shell 'settings put system screen_off_timeout 30000; svc power stayon false'
sleep 1
echo "--- state after restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
