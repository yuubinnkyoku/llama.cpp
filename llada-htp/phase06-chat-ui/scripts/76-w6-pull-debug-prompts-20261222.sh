#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
OUT=D:/llada-w0/logs/w6_20261222_debug_prompts.txt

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
"${ADB}" -s "${SERIAL}" pull /sdcard/Android/data/com.box.gallery.qwen4/files/w6-debug-prompts.txt "${OUT}"
echo "pull_rc=$?"
echo "--- file"
cat "${OUT}"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
