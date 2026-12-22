#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
TAG="${1:-w6_20261222_1820}"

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
echo "wake_before=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
"${ADB}" -s "${SERIAL}" shell 'input keyevent 224'
sleep 1
echo "--- dismiss keyguard"
"${ADB}" -s "${SERIAL}" shell 'wm dismiss-keyguard'
sleep 2
echo "--- focus after dismiss"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep -E "mCurrentFocus|mFocusedApp"'
echo "--- UI DUMP BEGIN"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_window.xml >/dev/null 2>&1; cat /sdcard/w6_window.xml'
echo "UI DUMP END"
"${ADB}" -s "${SERIAL}" exec-out screencap -p > "D:/llada-w0/logs/${TAG}_screen.png"
echo "screenshot_rc=$? file=D:/llada-w0/logs/${TAG}_screen.png"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
