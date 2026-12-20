#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
MANIFEST=/d/llada-w0/logs/w3-manifest.tsv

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
echo "--- devices"
"${ADB}" devices -l
echo "--- state before deploy"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/models; df -k /data/local/tmp; sha256sum ${ROOT}/bin/llada-token-probe ${ROOT}/bin/llama-diffusion-cli 2>/dev/null"

echo "--- delete old Q4_0 / Q6_K models"
"${ADB}" -s "${SERIAL}" shell "rm -f ${ROOT}/models/iLLaDA-8B-Instruct-Q4_0.gguf ${ROOT}/models/iLLaDA-8B-Instruct-Q6_K.gguf"
echo "rm_models_rc=$?"

while IFS=$'\t' read -r remote local sha; do
    if [ -z "${remote}" ]; then
        continue
    fi
    echo "push ${remote} size=$(stat -c %s "${local}")"
    "${ADB}" -s "${SERIAL}" push "${local}" "${remote}"
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        echo "FATAL: adb push failed rc=${rc} remote=${remote}" >&2
        exit 90
    fi
done < "${MANIFEST}"

"${ADB}" -s "${SERIAL}" shell "chmod 755 ${ROOT}/bin/llada-token-probe ${ROOT}/bin/llama-diffusion-cli ${ROOT}/bin/run-probe-device.sh"

echo "--- device sha256"
remote_shas="$("${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && sha256sum bin/llada-token-probe bin/llama-diffusion-cli bin/run-probe-device.sh prompts/*.txt models/iLLaDA-8B-Instruct-Q6_K.gguf" | tr -d '\r')"
echo "${remote_shas}"
expected="$(awk -F '\t' '{u=$1; sub("^/data/local/tmp/llada/", "", u); print $3 "  " u}' "${MANIFEST}" | sort)"
actual="$(printf '%s\n' "${remote_shas}" | sort)"
if [ "${expected}" != "${actual}" ]; then
    echo "FATAL: device sha256 mismatch" >&2
    diff <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") >&2
    exit 92
fi
echo "device_sha256_match=PASS"

echo "--- new binary smoke"
"${ADB}" -s "${SERIAL}" shell "LD_LIBRARY_PATH=${ROOT}/lib ${ROOT}/bin/llama-diffusion-cli --list-devices"
echo "list_devices_rc=$?"

echo "--- state after deploy"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/models ${ROOT}/bin; df -k /data/local/tmp"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
