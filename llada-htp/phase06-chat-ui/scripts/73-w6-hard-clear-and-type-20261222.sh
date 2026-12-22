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
focus="$("${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep mCurrentFocus' | tr -d '\r')"
echo "focus=${focus}"
if ! printf '%s\n' "${focus}" | grep -q 'com.box.gallery.qwen4'; then
    echo "FATAL: Box is not the foreground app" >&2
    exit 93
fi
ime="$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "current_ime=${ime}"
if ! printf '%s\n' "${ime}" | grep -q 'com.google.android.inputmethod.latin'; then
    echo "FATAL: Gboard is not the active IME" >&2
    exit 94
fi
echo "current_ime=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "--- move to end and send 400 DEL keycodes"
"${ADB}" -s "${SERIAL}" shell 'input keyevent 123'
keys=""
for _ in $(seq 1 400); do keys="${keys} 67"; done
"${ADB}" -s "${SERIAL}" shell "input keyevent${keys}"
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
