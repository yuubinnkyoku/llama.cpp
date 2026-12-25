#!/usr/bin/env bash
set -u

bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts/74-w84-restore-deployment-20261226.sh
rc=$?
if [ "${rc}" -ne 0 ]; then
    exit "${rc}"
fi

bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts/70-w84-preflight-wake-20261226.sh
exit $?
