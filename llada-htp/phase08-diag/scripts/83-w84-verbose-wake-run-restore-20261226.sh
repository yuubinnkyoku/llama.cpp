#!/usr/bin/env bash
set -u

S=/d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts
bash "${S}/70-w84-preflight-wake-20261226.sh"
rc=$?
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi

bash "${S}/82-w84-verbose-session-20261226.sh"
rc=$?

bash "${S}/73-w84-restore-screen-20261226.sh"
restore_rc=$?

if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi
exit "${restore_rc}"
