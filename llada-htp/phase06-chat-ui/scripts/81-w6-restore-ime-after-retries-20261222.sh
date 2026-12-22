#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ORIG_IME_FILE=/d/llada-w0/logs/w6_20261222_original_ime.txt
GBOARD=com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
"${ADB}" start-server
orig_ime="$(tr -d '\r\n' < "${ORIG_IME_FILE}")"
echo "ime_before=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
"${ADB}" -s "${SERIAL}" shell "ime set ${orig_ime}"
echo "ime_set_rc=$?"
"${ADB}" -s "${SERIAL}" shell "ime disable ${GBOARD}"
echo "ime_disable_rc=$?"
sleep 1
echo "ime_after=$("${ADB}" -s "${SERIAL}" shell 'settings get secure default_input_method' | tr -d '\r')"
echo "enabled=$("${ADB}" -s "${SERIAL}" shell 'ime list -s' | tr '\r\n' ' ')"
