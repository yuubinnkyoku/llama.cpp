#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
APK=D:/ghq/github.com/yuubinnkyoku/Box/Android/src/app/build/outputs/apk/release/app-release.apk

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
echo "wakefulness=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "--- before package/version"
"${ADB}" -s "${SERIAL}" shell 'dumpsys package com.box.gallery.qwen4 | grep -E "versionCode|versionName" | head -4'
echo "--- install W6 APK"
"${ADB}" -s "${SERIAL}" install -r "${APK}"
rc=$?
echo "install_rc=${rc}"
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
echo "--- after package/version"
"${ADB}" -s "${SERIAL}" shell 'dumpsys package com.box.gallery.qwen4 | grep -E "versionCode|versionName" | head -4'
echo "--- state after install"
"${ADB}" -s "${SERIAL}" shell 'dumpsys package com.box.gallery.qwen4 | grep -E "dataDir=|pkg=.*userId=|codePath=" | head -4; df -h /data | tail -1; grep MemAvailable /proc/meminfo'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
