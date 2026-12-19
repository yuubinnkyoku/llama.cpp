#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG_FILE=/data/local/tmp/llada/w2_screen_original.txt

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

echo "--- state before"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; dumpsys battery | grep plugged'

orig_timeout="$("${ADB}" -s "${SERIAL}" shell 'settings get system screen_off_timeout' | tr -d '\r')"
orig_stay="$("${ADB}" -s "${SERIAL}" shell 'settings get global stay_on_while_plugged_in' | tr -d '\r')"
echo "recorded_original_screen_off_timeout=${orig_timeout}"
echo "recorded_original_stay_on_while_plugged_in=${orig_stay}"
"${ADB}" -s "${SERIAL}" shell "printf 'screen_off_timeout=%s\nstay_on_while_plugged_in=%s\n' '${orig_timeout}' '${orig_stay}' > ${ORIG_FILE}"
"${ADB}" -s "${SERIAL}" shell "cat ${ORIG_FILE}"

echo "--- wake and keep screen on"
"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'

state="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: device did not become Awake" >&2
    exit 90
fi

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
