#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
MANIFEST=/d/llada-w0/logs/w1-runtime-manifest-bash.tsv

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

echo "--- target serial and device list"
echo "NPU_ADB=${ADB}"
echo "NPU_ADB_SERIAL=${SERIAL}"
"${ADB}" devices -l

echo "--- storage before"
"${ADB}" -s "${SERIAL}" shell 'df -k /data/local/tmp'

"${ADB}" -s "${SERIAL}" shell "mkdir -p ${ROOT}/bin ${ROOT}/lib ${ROOT}/prompts ${ROOT}/models ${ROOT}/results"
echo "mkdir_rc=$?"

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

"${ADB}" -s "${SERIAL}" shell "chmod 755 ${ROOT}/bin/llama-diffusion-cli ${ROOT}/bin/llada-token-probe ${ROOT}/bin/run-probe-device.sh"
echo "chmod_rc=$?"

echo "--- storage after"
"${ADB}" -s "${SERIAL}" shell 'df -k /data/local/tmp'

echo "--- device sha256"
remote_shas="$("${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && sha256sum lib/*.so bin/* prompts/* models/*.gguf")"
rc=$?
echo "remote_sha256_rc=${rc}"
printf '%s\n' "${remote_shas}"
if [ "${rc}" -ne 0 ]; then
    echo "FATAL: remote sha256 failed" >&2
    exit 91
fi

expected="$(awk -F '\t' '{u=$1; sub("^/data/local/tmp/llada/", "", u); print $3 "  " u}' "${MANIFEST}" | sort)"
actual="$(printf '%s\n' "${remote_shas}" | sort)"
if [ "${expected}" != "${actual}" ]; then
    echo "FATAL: device sha256 mismatch" >&2
    echo "--- expected"
    printf '%s\n' "${expected}" >&2
    echo "--- actual"
    printf '%s\n' "${actual}" >&2
    exit 92
fi
echo "device_sha256_match=PASS"

echo "--- runtime load smoke: --list-devices"
"${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && LD_LIBRARY_PATH=${ROOT}/lib ${ROOT}/bin/llama-diffusion-cli --list-devices"
list_rc=$?
echo "list_devices_rc=${list_rc}"

echo "--- screen state"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness'
echo "--- frequency caps"
"${ADB}" -s "${SERIAL}" shell 'for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq; do printf "%s=" "$f"; cat "$f" 2>/dev/null; done'

exit "${list_rc}"
