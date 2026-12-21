#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
LOCAL=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase04-speed/scripts/run-probe-device-alg.sh
REMOTE=/data/local/tmp/llada/bin/run-probe-device-alg.sh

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
"${ADB}" -s "${SERIAL}" push "${LOCAL}" "${REMOTE}"
rc=$?
echo "push_rc=${rc}"
"${ADB}" -s "${SERIAL}" shell "chmod 755 ${REMOTE}"
local_sha="$(sha256sum "${LOCAL}" | awk '{print $1}')"
remote_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${REMOTE}" | awk '{print $1}' | tr -d '\r')"
echo "runner_sha_local=${local_sha}"
echo "runner_sha_remote=${remote_sha}"
if [ "${local_sha}" != "${remote_sha}" ]; then
    echo "FATAL: alg runner sha mismatch" >&2
    exit 92
fi
echo "alg_runner_sha_match=PASS"
exit "${rc}"
