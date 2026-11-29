#!/bin/bash
set -u
bash /d/npu-gate/gate.sh with --project inkling2 -- bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/cleanup.sh
echo "cleanup rc=$?"
bash /d/npu-gate/gate.sh with --project inkling2 --min-mem 11 --mem-timeout 1800 -- bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/ts_ab.sh
echo "ab rc=$?"
bash /d/npu-gate/gate.sh with --project inkling2 --min-mem 11 --mem-timeout 1800 -- bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/ts_quality.sh
echo "quality rc=$?"