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
echo "--- before"
"${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep mCurrentFocus'
echo "--- hold volume up then power via input keyevents"
"${ADB}" -s "${SERIAL}" shell 'input keyevent 24; sleep 0.2; input keyevent 26'
sleep 2
echo "--- after key events"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; dumpsys window | grep mCurrentFocus'
if "${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | grep -q Dozing; then
    "${ADB}" -s "${SERIAL}" shell 'input keyevent 224'
    sleep 1
fi
echo "--- UI DUMP BEGIN"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_window.xml >/dev/null 2>&1; cat /sdcard/w6_window.xml'
echo "UI DUMP END"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
