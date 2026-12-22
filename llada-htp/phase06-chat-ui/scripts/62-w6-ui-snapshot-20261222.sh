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
state="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wake_state_before=${state}"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    "${ADB}" -s "${SERIAL}" shell 'input keyevent 224'
    sleep 1
fi
echo "wake_state_after=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "--- am start MainActivity"
"${ADB}" -s "${SERIAL}" shell 'am start -W -n com.box.gallery.qwen4/com.box.gallery.MainActivity'
sleep 8
echo "--- current focus"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp"'
echo "--- UI DUMP BEGIN"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_window.xml >/dev/null 2>&1; cat /sdcard/w6_window.xml'
echo "UI DUMP END"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
