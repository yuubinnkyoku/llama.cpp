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

echo "--- focus"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp" | head -n 8'
echo "--- resumed"
"${ADB}" -s "${SERIAL}" shell 'dumpsys activity activities | grep -E "ResumedActivity|topResumedActivity" | head -n 12'
echo "--- media sessions"
"${ADB}" -s "${SERIAL}" shell 'dumpsys media_session | grep -E "state=PlaybackState|state=PLAYING|metadata:" | head -n 20'
echo "--- audio playback"
"${ADB}" -s "${SERIAL}" shell 'dumpsys audio | grep -E "AudioPlaybackConfiguration|state:started|state=started" | head -n 12'
echo "--- mem"
"${ADB}" -s "${SERIAL}" shell 'grep -E "MemTotal|MemAvailable|SwapTotal|SwapFree" /proc/meminfo'
