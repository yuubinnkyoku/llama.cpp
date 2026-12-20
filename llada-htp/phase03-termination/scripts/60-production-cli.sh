#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ROOT=/data/local/tmp/llada
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
MODEL="${ROOT}/models/iLLaDA-8B-Instruct-Q6_K.gguf"
PROMPT="${1:?usage: 60-production-cli.sh PROMPT_ID}"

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
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in'

timeout 1800s "${ADB}" -s "${SERIAL}" shell "cd ${ROOT} && LD_LIBRARY_PATH=${ROOT}/lib ${ROOT}/bin/llama-diffusion-cli -m ${MODEL} -p \"\$(cat ${ROOT}/prompts/${PROMPT}.txt)\" -ngl 33 -t 16 -c 192 -b 160 -ub 160 --diffusion-block-length 32 --diffusion-steps 160 --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy --diffusion-early-stop"
rc=$?
echo "production_cli_rc=${rc}"
exit "${rc}"
