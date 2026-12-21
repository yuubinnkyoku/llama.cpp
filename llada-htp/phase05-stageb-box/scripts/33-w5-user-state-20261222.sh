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

"${ADB}" start-server
echo "adb_start_server_rc=$?"
echo "current_user=$("${ADB}" -s "${SERIAL}" shell am get-current-user | tr -d '\r')"
echo "--- qwen4 package by user"
for user in 0 10; do
    echo "user ${user}: $("${ADB}" -s "${SERIAL}" shell "cmd package list packages --user ${user} | grep com.box.gallery.qwen4" | tr -d '\r')"
done
echo "--- installed path/version for qwen4 (all users via pm path)"
"${ADB}" -s "${SERIAL}" shell 'pm path com.box.gallery.qwen4; dumpsys package com.box.gallery.qwen4 | grep -E "versionCode=|versionName=" | head -4'
echo "--- top activity"
"${ADB}" -s "${SERIAL}" shell 'dumpsys activity activities | grep -m 2 mResumedActivity'
echo "--- screen"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
