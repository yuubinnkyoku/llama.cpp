#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w5.1-paired-results-20261222
TAG=w51_20261222_r1_k5_math2
REMOTE=/data/local/tmp/llada/results/${TAG}.json
LOCAL=${RESULT_DIR}/${TAG}.json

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
"${ADB}" -s "${SERIAL}" shell "ls -l ${REMOTE}; sha256sum ${REMOTE}"
if [ -e "${LOCAL}" ]; then
    echo "FATAL: local target already exists" >&2
    exit 91
fi
"${ADB}" -s "${SERIAL}" pull "${REMOTE}" "${LOCAL}"
rc=$?
echo "pull_rc=${rc}"
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
"${ADB}" -s "${SERIAL}" shell "sha256sum ${REMOTE}" | awk '{print $1}' | tr -d '\r' > D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.remote.sha
sha256sum "${LOCAL}" | awk '{print $1}' > D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.local.sha
echo "local_sha=$(cat D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.local.sha)"
echo "remote_sha=$(cat D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.remote.sha)"
if ! cmp -s D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.local.sha D:/llada-w0/logs/w5.1_20261222_1604_recovered_json.remote.sha; then
    echo "FATAL: recovered json sha mismatch" >&2
    exit 92
fi
echo "recovered_json_sha_match=PASS"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
