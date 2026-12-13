#!/usr/bin/env bash
# Phase 84: the plain upstream set produced wrong token ids in the A/B/A run.
# Three runs to place the cause:
#   1. B-old  = a9d9b7e28 (the Phase 83 baseline that was correct)
#   2. B      = 6790357d4 again (reproducibility)
#   3. B-nofusion = 6790357d4 with GGML_HEXAGON_OPFUSION=0
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p84_session3.sh
set -u
export MSYS_NO_PATHCONV=1
H="$(cd "$(dirname "$0")" && pwd)"
BOLD=D:/ghq/github.com/yuubinnkyoku/llama.cpp-b82/build/b82
B=D:/ghq/github.com/yuubinnkyoku/llama.cpp-u84/build/u84
F='P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E_DONE|P84R done|P84R NO_DEVICE'

echo "=== 1. B-old a9d9b7e28 ==="
BUILD=$BOLD bash "$H/p84_run.sh" up84bold c84bold 44 128 2>&1 | grep -E "$F"

echo "=== 2. B 6790357d4 again ==="
BUILD=$B bash "$H/p84_run.sh" up84b c84b2 44 128 2>&1 | grep -E "$F"

echo "=== 3. B 6790357d4 fusion off ==="
GGML_HEXAGON_OPFUSION=0 BUILD=$B bash "$H/p84_run.sh" up84b c84bnf 44 128 2>&1 | grep -E "$F"

echo "=== gate status ==="
bash /d/npu-gate/gate.sh status
