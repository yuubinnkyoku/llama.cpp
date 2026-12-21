#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
PKG=com.box.gallery.qwen4
MIRROR=/sdcard/Android/data/${PKG}/files/llada-out

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

"${ADB}" start-server
echo "adb_start_server_rc=$?"
echo "uptime=$("${ADB}" -s "${SERIAL}" shell 'cut -d" " -f1 /proc/uptime' | tr -d '\r')"
echo "--- process"
"${ADB}" -s "${SERIAL}" shell "ps -A -o PID,PPID,ELAPSED,RSS,NAME | grep -E 'qwen4|llada|probe' | grep -v grep"
echo "--- service"
"${ADB}" -s "${SERIAL}" shell "dumpsys activity services ${PKG} | head -60"
echo "--- top activity"
"${ADB}" -s "${SERIAL}" shell "dumpsys activity activities | grep -E 'mResumedActivity|topResumedActivity|ResumedActivity' | head -5"
echo "--- external mirror"
"${ADB}" -s "${SERIAL}" shell "ls -lh ${MIRROR} 2>&1 | head -30; tail -20 ${MIRROR}/llada_native.log 2>/dev/null || true"
echo "--- run-as internal listing"
"${ADB}" -s "${SERIAL}" shell "run-as ${PKG} ls -lh files/llada files/llada/models files/llada/htp 2>&1 | head -30"
echo "--- app data stat attempt"
"${ADB}" -s "${SERIAL}" shell "ls -l /data/user/0/${PKG}/files/llada/models 2>&1 | head -10"
echo "--- disk/mem/screen"
"${ADB}" -s "${SERIAL}" shell 'df -h /data | tail -1; grep MemAvailable /proc/meminfo; dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
echo "--- logcat probe tail (may be restricted)"
"${ADB}" -s "${SERIAL}" logcat -d -t 100 2>&1 | tail -30
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
