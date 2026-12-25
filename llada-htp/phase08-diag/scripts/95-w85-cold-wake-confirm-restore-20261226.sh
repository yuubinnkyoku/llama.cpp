#!/usr/bin/env bash
set -u

S=/d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts
bash "${S}/90-w85-preflight-wake-20261226.sh"
rc=$?
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi

bash "${S}/94-w85-cold-confirm-20261226.sh"
rc=$?

bash "${S}/92-w85-restore-screen-20261226.sh"
restore_rc=$?

if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
exit "${restore_rc}"
