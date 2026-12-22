#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ROOT=/data/local/tmp/llada
ORIG_FILE=/data/local/tmp/llada/w5.1_screen_original_20261222.txt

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
orig="$("${ADB}" -s "${SERIAL}" shell "cat ${ORIG_FILE}" | tr -d '\r')"
echo "--- recorded W4.1 screen original"
printf '%s\n' "${orig}"
orig_timeout="$(printf '%s\n' "${orig}" | sed -n 's/^screen_off_timeout=//p')"
orig_stay="$(printf '%s\n' "${orig}" | sed -n 's/^stay_on_while_plugged_in=//p')"
if [ -z "${orig_timeout}" ] || [ -z "${orig_stay}" ]; then
    echo "FATAL: original screen settings file not usable" >&2
    exit 91
fi

echo "--- state before restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
"${ADB}" -s "${SERIAL}" shell "settings put system screen_off_timeout ${orig_timeout}; settings put global stay_on_while_plugged_in ${orig_stay}"
sleep 1
echo "--- state after restore"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'
echo "--- final model state"
"${ADB}" -s "${SERIAL}" shell 'ls -l /data/local/tmp/llada/models; sha256sum /data/local/tmp/llada/models/*.gguf 2>/dev/null || true; test ! -e /data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q4_K_M.gguf && echo Q4_K_M_absent || echo Q4_K_M_present'
echo "--- final device binaries"
"${ADB}" -s "${SERIAL}" shell 'sha256sum /data/local/tmp/llada/bin/llama-diffusion-cli /data/local/tmp/llada/bin/llada-token-probe /data/local/tmp/llada/bin/run-probe-device.sh'
echo "--- storage"
"${ADB}" -s "${SERIAL}" shell 'df -h /data/local/tmp | tail -2'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
