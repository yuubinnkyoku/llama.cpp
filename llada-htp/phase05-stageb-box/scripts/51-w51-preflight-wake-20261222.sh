#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ROOT=/data/local/tmp/llada
ORIG=/data/local/tmp/llada/w5.1_screen_original_20261222.txt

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
echo "serial_arg=${SERIAL}"
"${ADB}" devices -l
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
if [ "${board}" != "324753221196" ]; then
    echo "FATAL: unexpected board serial ${board}" >&2
    exit 91
fi

echo "--- before wake screen/mem/models"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
"${ADB}" -s "${SERIAL}" shell "ls -lh ${ROOT}/models 2>/dev/null || true"

orig_timeout="$("${ADB}" -s "${SERIAL}" shell 'settings get system screen_off_timeout' | tr -d '\r')"
orig_stay="$("${ADB}" -s "${SERIAL}" shell 'settings get global stay_on_while_plugged_in' | tr -d '\r')"
echo "original_screen_timeout=${orig_timeout}"
echo "original_stay_on=${orig_stay}"
if [ -z "${orig_timeout}" ] || [ -z "${orig_stay}" ]; then
    echo "FATAL: could not read current screen settings" >&2
    exit 92
fi
"${ADB}" -s "${SERIAL}" shell "mkdir -p ${ROOT}; printf 'screen_off_timeout=%s\nstay_on_while_plugged_in=%s\n' '${orig_timeout}' '${orig_stay}' > ${ORIG}"
echo "--- stored"
"${ADB}" -s "${SERIAL}" shell "cat ${ORIG}"

"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
echo "--- after wake screen/mem"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
state="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${state}"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: device is not Awake" >&2
    exit 90
fi
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
