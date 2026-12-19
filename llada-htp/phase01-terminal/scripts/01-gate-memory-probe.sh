#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:-adb}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"

echo "serial=${SERIAL}"
sleep 1
echo "GATE_STATUS_BEGIN"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_END"

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

echo "--- device identity"
"${ADB}" -s "${SERIAL}" shell 'getprop ro.product.model; getprop ro.product.device; getprop ro.build.version.release; getprop ro.product.cpu.abi; getprop ro.serialno'
echo "--- meminfo"
"${ADB}" -s "${SERIAL}" shell 'cat /proc/meminfo | head -n 8'
echo "--- meminfo summary"
"${ADB}" -s "${SERIAL}" shell 'dumpsys meminfo | head -n 45'
echo "--- top processes by RSS"
"${ADB}" -s "${SERIAL}" shell 'ps -A -o PID,USER,RSS,NAME | sort -k3 -nr | head -n 25'
echo "--- screen"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep -E "mWakefulness=|mScreenOn" | head -n 6'
echo "--- frequency caps"
"${ADB}" -s "${SERIAL}" shell 'for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq; do printf "%s=" "$f"; cat "$f" 2>/dev/null; done'
