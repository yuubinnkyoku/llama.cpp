#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG_IME_FILE=/d/llada-w0/logs/w6_20261222_original_ime.txt
GBOARD=com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME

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
orig_ime="$(tr -d '\r\n' < "${ORIG_IME_FILE}")"
echo "original_ime=${orig_ime}"
echo "ime_before=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
"${ADB}" -s "${SERIAL}" shell "ime set ${orig_ime}"
echo "ime_set_rc=$?"
"${ADB}" -s "${SERIAL}" shell "ime disable ${GBOARD}"
echo "ime_disable_gboard_rc=$?"
sleep 1
echo "ime_after=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "enabled_after=$("${ADB}" -s "${SERIAL}" shell 'ime list -s' | tr '\r\n' ' ')"

echo "--- screen original file"
"${ADB}" -s "${SERIAL}" shell 'cat /data/local/tmp/llada/w6_screen_original_20261222.txt'
orig_off="$("${ADB}" -s "${SERIAL}" shell "grep '^screen_off_timeout=' /data/local/tmp/llada/w6_screen_original_20261222.txt" | cut -d= -f2 | tr -d '\r')"
orig_stay="$("${ADB}" -s "${SERIAL}" shell "grep '^stay_on_while_plugged_in=' /data/local/tmp/llada/w6_screen_original_20261222.txt" | cut -d= -f2 | tr -d '\r')"
echo "restoring screen_off_timeout=${orig_off} stay_on_while_plugged_in=${orig_stay}"
"${ADB}" -s "${SERIAL}" shell "settings put system screen_off_timeout ${orig_off}; settings put global stay_on_while_plugged_in ${orig_stay}"
sleep 1
echo "after_restore=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in' | tr '\r\n' ' ')"
wake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
if printf '%s\n' "${wake}" | grep -q 'mWakefulness=Awake'; then
    echo "sending KEYCODE_SLEEP to restore original Dozing state"
    "${ADB}" -s "${SERIAL}" shell 'input keyevent 223'
    sleep 2
fi
echo "after_sleep=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in' | tr '\r\n' ' ')"
"${ADB}" -s "${SERIAL}" shell 'rm -f /sdcard/Android/data/com.box.gallery.qwen4/files/w6-debug-prompts.txt'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
