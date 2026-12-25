#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ROOT=/data/local/tmp/llada
ORIG=/data/local/tmp/llada/w84_screen_original_20261226.txt
WANT_IQ4=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
WANT_PROBE=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
"${ADB}" start-server
echo "serial_arg=${SERIAL}"
"${ADB}" devices -l
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91

echo "--- before preflight"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo; uptime'
"${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/llada-token-probe ${ROOT}/bin/run-probe-device.sh ${ROOT}/lib/libllama.so ${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf"
probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/llada-token-probe" | awk '{print $1}' | tr -d '\r')"
iq4_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf" | awk '{print $1}' | tr -d '\r')"
[ "${probe_sha}" = "${WANT_PROBE}" ] || exit 92
[ "${iq4_sha}" = "${WANT_IQ4}" ] || exit 93

orig_timeout="$("${ADB}" -s "${SERIAL}" shell 'settings get system screen_off_timeout' | tr -d '\r')"
orig_stay="$("${ADB}" -s "${SERIAL}" shell 'settings get global stay_on_while_plugged_in' | tr -d '\r')"
echo "original_screen_timeout=${orig_timeout}"
echo "original_stay_on=${orig_stay}"
if [ -z "${orig_timeout}" ] || [ -z "${orig_stay}" ]; then
    echo "FATAL: could not read current screen settings" >&2
    exit 94
fi
"${ADB}" -s "${SERIAL}" shell "printf 'screen_off_timeout=%s\nstay_on_while_plugged_in=%s\n' '${orig_timeout}' '${orig_stay}' > ${ORIG}"
echo "--- recorded W8.4 screen original"
"${ADB}" -s "${SERIAL}" shell "cat ${ORIG}"

"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
echo "--- after wake"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
echo "--- gate status after"
bash /d/npu-gate/gate.sh status

