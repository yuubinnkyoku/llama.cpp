#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
Q6=${ROOT}/models/iLLaDA-8B-Instruct-Q6_K.gguf
Q4=${ROOT}/models/iLLaDA-8B-Instruct-Q4_0.gguf
LOCAL_Q4=D:/llada-w0/out/q4_0/iLLaDA-8B-Instruct-Q4_0-run1.gguf
Q4_SHA=fb09e167e754c594972bdc2d92a16ac38e2fe6fdab3c7757344b2d4309a87e6f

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
echo "--- before swap"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/models; df -k /data/local/tmp; sha256sum ${Q6}"
"${ADB}" -s "${SERIAL}" shell "rm -f ${Q6}"
echo "rm_q6_rc=$?"
echo "--- after delete / push Q4"
"${ADB}" -s "${SERIAL}" shell 'df -k /data/local/tmp'
"${ADB}" -s "${SERIAL}" push "${LOCAL_Q4}" "${Q4}"
echo "push_q4_rc=$?"
"${ADB}" -s "${SERIAL}" shell "chmod 644 ${Q4}"
got="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${Q4}" | awk '{print $1}' | tr -d '\r')"
echo "q4_sha256=${got}"
if [ "${got}" != "${Q4_SHA}" ]; then
    echo "FATAL: Q4 sha256 mismatch" >&2
    exit 92
fi
echo "--- after swap"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/models; df -k /data/local/tmp"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
