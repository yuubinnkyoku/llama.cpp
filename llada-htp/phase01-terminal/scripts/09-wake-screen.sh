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

echo "--- before"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; dumpsys battery | grep plugged; settings get system screen_off_timeout'
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp" | head -n 4'

echo "--- wake and keep screen on"
"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP'
"${ADB}" -s "${SERIAL}" shell 'wm dismiss-keyguard'
"${ADB}" -s "${SERIAL}" shell 'svc power stayon true'
"${ADB}" -s "${SERIAL}" shell 'settings put system screen_off_timeout 1800000'
sleep 1

echo "--- after"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout'
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp" | head -n 4'
echo "--- frequency caps"
"${ADB}" -s "${SERIAL}" shell 'for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq; do printf "%s=" "$f"; cat "$f" 2>/dev/null; done'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
