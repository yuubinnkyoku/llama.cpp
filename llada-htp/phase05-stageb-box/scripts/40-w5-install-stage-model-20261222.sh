#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
APK=D:/ghq/github.com/yuubinnkyoku/Box/Android/src/app/build/outputs/apk/release/app-release.apk
SOURCE=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
EXT_DIR=/sdcard/Android/data/com.box.gallery.qwen4/files/llada
EXT_MODEL=${EXT_DIR}/iLLaDA-8B-Instruct-IQ4_XS.gguf
WANT=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346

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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
echo "--- before package/version"
"${ADB}" -s "${SERIAL}" shell 'dumpsys package com.box.gallery.qwen4 | grep -E "versionCode|versionName" | head -4'
echo "--- install W5 APK"
"${ADB}" -s "${SERIAL}" install -r "${APK}"
rc=$?
echo "install_rc=${rc}"
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
echo "--- after package/version"
"${ADB}" -s "${SERIAL}" shell 'dumpsys package com.box.gallery.qwen4 | grep -E "versionCode|versionName" | head -4'

echo "--- stage IQ4_XS model to app external files"
"${ADB}" -s "${SERIAL}" shell "ls -l ${SOURCE}; df -h /data | tail -1"
"${ADB}" -s "${SERIAL}" shell "mkdir -p ${EXT_DIR}"
if [ "$("${ADB}" -s "${SERIAL}" shell "sha256sum ${EXT_MODEL} 2>/dev/null | awk '{print \$1}'" | tr -d '\r')" != "${WANT}" ]; then
    "${ADB}" -s "${SERIAL}" shell "timeout 1800s cp ${SOURCE} ${EXT_MODEL}"
    rc=$?
    echo "copy_external_rc=${rc}"
    if [ "${rc}" -ne 0 ]; then
        exit "${rc}"
    fi
    "${ADB}" -s "${SERIAL}" shell "sync"
fi
got="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${EXT_MODEL}" | awk '{print $1}' | tr -d '\r')"
echo "external_model_sha=${got}"
echo "external_model_want=${WANT}"
if [ "${got}" != "${WANT}" ]; then
    echo "FATAL: external model sha mismatch" >&2
    exit 92
fi
echo "external_model_sha_match=PASS"
echo "--- after staging"
"${ADB}" -s "${SERIAL}" shell "ls -lh ${EXT_MODEL}; df -h /data | tail -1; grep MemAvailable /proc/meminfo"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
