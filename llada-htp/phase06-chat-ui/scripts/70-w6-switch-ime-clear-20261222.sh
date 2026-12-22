#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
W6_IME=com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME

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
orig="$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "original_ime=${orig}"
printf '%s\n' "${orig}" > D:/llada-w0/logs/w6_20261222_original_ime.txt
echo "wake=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "--- set Gboard"
"${ADB}" -s "${SERIAL}" shell "ime set ${W6_IME}"
sleep 1
echo "current_ime=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "--- focus field and Ctrl+A, DEL"
"${ADB}" -s "${SERIAL}" shell 'input tap 320 2300'
sleep 1
"${ADB}" -s "${SERIAL}" shell 'input keycombination 113 29'
sleep 1
"${ADB}" -s "${SERIAL}" shell 'input keyevent 67'
sleep 1
echo "--- UI DUMP BEGIN"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_window.xml >/dev/null 2>&1; cat /sdcard/w6_window.xml'
echo "UI DUMP END"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
