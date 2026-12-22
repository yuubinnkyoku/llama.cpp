#!/usr/bin/env bash
set -u

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
exec D:/llada-w0/venv-hfref/Scripts/python.exe \
    D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase06-chat-ui/scripts/77-w6-ui-driver-20261222.py "$@"
