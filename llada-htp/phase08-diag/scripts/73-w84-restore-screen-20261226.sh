#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG_FILE=/data/local/tmp/llada/w84_screen_original_20261226.txt

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
"${ADB}" start-server
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91

orig="$("${ADB}" -s "${SERIAL}" shell "cat ${ORIG_FILE}" | tr -d '\r')"
echo "--- recorded W8.4 screen original"
printf '%s\n' "${orig}"
orig_timeout="$(printf '%s\n' "${orig}" | sed -n 's/^screen_off_timeout=//p')"
orig_stay="$(printf '%s\n' "${orig}" | sed -n 's/^stay_on_while_plugged_in=//p')"
if [ -z "${orig_timeout}" ] || [ -z "${orig_stay}" ]; then
    echo "FATAL: original screen settings file not usable" >&2
    exit 92
fi

echo "--- state before restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
"${ADB}" -s "${SERIAL}" shell "settings put system screen_off_timeout ${orig_timeout}; settings put global stay_on_while_plugged_in ${orig_stay}"
sleep 1
echo "--- state after restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
if printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "--- still Awake; send KEYCODE_SLEEP to return to prior Dozing state"
    "${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_SLEEP'
    sleep 1
    echo "after_sleep_wakefulness=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
fi
echo "--- final device screen and binaries"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; sha256sum /data/local/tmp/llada/bin/llada-token-probe /data/local/tmp/llada/bin/run-probe-device.sh /data/local/tmp/llada/lib/libllama.so /data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status


