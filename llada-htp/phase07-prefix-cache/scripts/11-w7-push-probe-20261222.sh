#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
LOCAL_BIN=D:/llada-w0/build-w1-android/llada-token-probe
LOCAL_LIB=D:/llada-w0/build-w1-android/bin/libllama.so
LOCAL_COMMON=D:/llada-w0/build-w1-android/bin/libllama-common.so
REMOTE_BIN=/data/local/tmp/llada/bin/llada-token-probe
REMOTE_LIB=/data/local/tmp/llada/lib/libllama.so
REMOTE_COMMON=/data/local/tmp/llada/lib/libllama-common.so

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
for item in "${LOCAL_BIN}|${REMOTE_BIN}" "${LOCAL_LIB}|${REMOTE_LIB}" "${LOCAL_COMMON}|${REMOTE_COMMON}"; do
    local_file="${item%%|*}"
    remote_file="${item##*|}"
    before_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${remote_file} 2>/dev/null" | awk '{print $1}' | tr -d '\r')"
    echo "sha_before=${before_sha} remote=${remote_file}"
    "${ADB}" -s "${SERIAL}" push "${local_file}" "${remote_file}"
    rc=$?
    echo "push_rc=${rc} remote=${remote_file}"
    if [ "${rc}" -ne 0 ]; then
        exit "${rc}"
    fi
    if [ "${remote_file}" = "${REMOTE_BIN}" ]; then
        "${ADB}" -s "${SERIAL}" shell "chmod 755 ${REMOTE_BIN}"
    fi
    local_sha="$(sha256sum "${local_file}" | awk '{print $1}')"
    remote_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${remote_file}" | awk '{print $1}' | tr -d '\r')"
    echo "sha_local=${local_sha} remote=${remote_file}"
    echo "sha_remote=${remote_sha} remote=${remote_file}"
    if [ "${local_sha}" != "${remote_sha}" ]; then
        echo "FATAL: binary sha mismatch remote=${remote_file}" >&2
        exit 92
    fi
done
sleep 1
echo "wakefulness=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
