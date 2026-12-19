#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
SERIAL="192.168.55.15:5555"
ADB="${NPU_ADB:-adb}"

echo "bootstrap serial expected: ${SERIAL}"
date '+started: %F %T %z'

echo "adb start-server:"
"${ADB}" start-server
echo "rc=$?"

echo "adb connect:"
"${ADB}" connect "${SERIAL}"
echo "rc=$?"

echo "adb devices -l:"
"${ADB}" devices -l
echo "rc=$?"

sleep 1
echo "GATE_STATUS_BEGIN"
bash /d/npu-gate/gate.sh status
status_rc=$?
echo "GATE_STATUS_END rc=${status_rc}"

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    printf '%s\n' "${st}" >&2
    exit 89
fi

echo "gate project assertion: PASS"

echo "NPU_ADB_SERIAL=${NPU_ADB_SERIAL:-unset}"
echo "adb devices:"
"${ADB}" devices
