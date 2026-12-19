#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
MANIFEST=/d/llada-w0/logs/w1-runtime-manifest-bash.tsv
LOCAL_RUNNER=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase01-terminal/scripts/run-probe-device.sh

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

echo "--- update runner script with pswpout fields"
"${ADB}" -s "${SERIAL}" push "${LOCAL_RUNNER}" "${ROOT}/bin/run-probe-device.sh"
push_rc=$?
echo "runner_push_rc=${push_rc}"
if [ "${push_rc}" -ne 0 ]; then
    exit 90
fi
"${ADB}" -s "${SERIAL}" shell "chmod 755 ${ROOT}/bin/run-probe-device.sh"

echo "--- device sha256 after runner update"
remote_shas="$("${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && sha256sum lib/*.so bin/* prompts/* models/*.gguf" | tr -d '\r')"
rc=$?
echo "remote_sha256_rc=${rc}"
printf '%s\n' "${remote_shas}"
expected="$(awk -F '\t' '{u=$1; sub("^/data/local/tmp/llada/", "", u); print $3 "  " u}' "${MANIFEST}" | sort)"
actual="$(printf '%s\n' "${remote_shas}" | sort)"
if [ "${expected}" != "${actual}" ]; then
    echo "FATAL: device sha256 mismatch" >&2
    diff <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") >&2
    exit 92
fi
echo "device_sha256_match=PASS"
echo "device_files=$(printf '%s\n' "${actual}" | wc -l)"

echo "--- storage after deploy"
"${ADB}" -s "${SERIAL}" shell 'df -k /data/local/tmp'
echo "--- installed files"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/bin ${ROOT}/lib ${ROOT}/prompts ${ROOT}/models"
echo "--- runtime load smoke: --list-devices"
"${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && LD_LIBRARY_PATH=${ROOT}/lib ${ROOT}/bin/llama-diffusion-cli --list-devices"
list_rc=$?
echo "list_devices_rc=${list_rc}"

echo "--- screen state"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
echo "--- gate status after"
bash /d/npu-gate/gate.sh status

exit "${list_rc}"
