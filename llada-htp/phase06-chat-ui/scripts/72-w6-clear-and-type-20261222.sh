#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
NAME="${1:?prompt name is required}"
PROMPT_FILE="D:/llada-w0/w6-prompts/${NAME}.txt"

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
echo "wake_state=${state}"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
echo "current_ime=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "--- clear via Ctrl+A, DEL (field is already focused)"
"${ADB}" -s "${SERIAL}" shell 'input keycombination 113 29'
sleep 1
"${ADB}" -s "${SERIAL}" shell 'input keyevent 67'
sleep 1
prompt="$(cat "${PROMPT_FILE}")"
enc="${prompt// /%s}"
echo "--- type prompt name=${NAME} bytes=${#prompt}"
"${ADB}" -s "${SERIAL}" shell "input text '${enc}'"
sleep 1
echo "--- UI DUMP BEGIN"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_window.xml >/dev/null 2>&1; cat /sdcard/w6_window.xml'
echo "UI DUMP END"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
