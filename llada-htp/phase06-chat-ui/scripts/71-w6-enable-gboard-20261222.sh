#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
W6_IME=com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME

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
echo "--- enabled before"
"${ADB}" -s "${SERIAL}" shell 'ime list -s'
echo "--- enable"
"${ADB}" -s "${SERIAL}" shell "ime enable ${W6_IME}"
echo "--- set"
"${ADB}" -s "${SERIAL}" shell "ime set ${W6_IME}"
sleep 1
echo "--- enabled after"
"${ADB}" -s "${SERIAL}" shell 'ime list -s'
echo "current_ime=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
