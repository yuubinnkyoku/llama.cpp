#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:-adb}"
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

echo "--- before mem"
"${ADB}" -s "${SERIAL}" shell 'grep -E "MemAvailable|SwapFree" /proc/meminfo'
echo "--- before focus"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp" | head -n 4'
echo "--- am kill-all"
"${ADB}" -s "${SERIAL}" shell 'am kill-all'
echo "rc=$?"
sleep 3
echo "--- after mem"
"${ADB}" -s "${SERIAL}" shell 'grep -E "MemAvailable|SwapFree" /proc/meminfo'
echo "--- after focus"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp" | head -n 4'
echo "--- after audio state"
"${ADB}" -s "${SERIAL}" shell 'dumpsys media_session | grep -E "state=PlaybackState" | head -n 5'
