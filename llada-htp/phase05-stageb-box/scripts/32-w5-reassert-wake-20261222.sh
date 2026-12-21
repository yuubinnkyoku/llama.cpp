#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG=/data/local/tmp/llada/w5_screen_original_20261222.txt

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
state=""
for attempt in 1 2 3 4 5 6; do
    sleep 2
    state="$("${ADB}" -s "${SERIAL}" get-state 2>&1 | tr -d '\r')"
    if [ "${state}" = "device" ]; then
        break
    fi
    echo "get_state_attempt=${attempt} state=${state}"
done
"${ADB}" devices -l
echo "get_state=${state}"
if [ "${state}" != "device" ]; then
    echo "FATAL: configured serial is not device" >&2
    exit 91
fi
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
if [ "${board}" != "324753221196" ]; then
    echo "FATAL: unexpected board serial ${board}" >&2
    exit 91
fi

echo "--- recorded original (must not be overwritten now)"
orig="$("${ADB}" -s "${SERIAL}" shell "cat ${ORIG}" | tr -d '\r')"
printf '%s\n' "${orig}"
orig_timeout="$(printf '%s\n' "${orig}" | sed -n 's/^screen_off_timeout=//p')"
orig_stay="$(printf '%s\n' "${orig}" | sed -n 's/^stay_on_while_plugged_in=//p')"
if [ "${orig_timeout}" != "30000" ] || [ "${orig_stay}" != "0" ]; then
    echo "FATAL: stored original is not 30000/0" >&2
    exit 92
fi

echo "--- before reassert"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
echo "--- after reassert"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
ws="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${ws}"
if ! printf '%s\n' "${ws}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: device not Awake" >&2
    exit 90
fi
bash /d/npu-gate/gate.sh status
