#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
EXT=/sdcard/Android/data/com.box.gallery.qwen4/files/llada/iLLaDA-8B-Instruct-IQ4_XS.gguf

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
echo "--- external staging before"
"${ADB}" -s "${SERIAL}" shell "ls -lh ${EXT}; sha256sum ${EXT}"
"${ADB}" -s "${SERIAL}" shell "rm -f ${EXT}"
if "${ADB}" -s "${SERIAL}" shell "test ! -e ${EXT}" >/dev/null 2>&1; then
    echo "EXTERNAL_STAGING_REMOVED"
else
    echo "FATAL: external model still present" >&2
    exit 93
fi
echo "--- after"
"${ADB}" -s "${SERIAL}" shell 'ls -lh /sdcard/Android/data/com.box.gallery.qwen4/files/llada 2>/dev/null || true; df -h /data | tail -1; grep MemAvailable /proc/meminfo'
bash /d/npu-gate/gate.sh status
