#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG_FILE=/data/local/tmp/llada/w3_screen_original.txt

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
echo "--- stored W4 screen original (must stay untouched)"
"${ADB}" -s "${SERIAL}" shell "cat ${ORIG_FILE}" | tr -d '\r'
orig="$("${ADB}" -s "${SERIAL}" shell "cat ${ORIG_FILE}" | tr -d '\r')"
if [ "$(printf '%s\n' "${orig}" | sed -n 's/^screen_off_timeout=//p')" != "30000" ] || \
   [ "$(printf '%s\n' "${orig}" | sed -n 's/^stay_on_while_plugged_in=//p')" != "0" ]; then
    echo "FATAL: stored original screen values are not 30000/0; refusing to overwrite them" >&2
    exit 91
fi
echo "--- state before re-wake"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'

"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
state="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${state}"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: device is not Awake" >&2
    exit 90
fi

echo "--- state after re-wake"
"${ADB}" -s "${SERIAL}" shell 'settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
