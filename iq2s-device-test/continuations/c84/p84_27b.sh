#!/usr/bin/env bash
# Phase 84 goal 3: 27B A/B/A in one gate session.
#   A = rebased 6 commit branch (build r84)  B = plain upstream 6790357d4 (build u84)
#   CPU reference first (ngl 0), then A1, B, A2.
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p84_27b.sh
set -uo pipefail
export MSYS_NO_PATHCONV=1
H="$(cd "$(dirname "$0")" && pwd)"
A=D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84/build/r84
U=D:/ghq/github.com/yuubinnkyoku/llama.cpp-u84/build/u84

echo "=== CPU reference (ngl 0) ==="
BUILD=$A NO_LOGITS=0 bash "$H/p84_run.sh" up84a c84cpu 0 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E_DONE|P84E REFUSING|P84R done|P84R NO_DEVICE"
echo "=== A1 (rebase, ngl 44) ==="
BUILD=$A bash "$H/p84_run.sh" up84a c84a1 44 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E_DONE|P84E REFUSING|P84R done"
echo "=== B (plain master, ngl 44) ==="
BUILD=$U bash "$H/p84_run.sh" up84b c84b 44 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E_DONE|P84E REFUSING|P84R done"
echo "=== A2 (rebase again, ngl 44) ==="
BUILD=$A bash "$H/p84_run.sh" up84a c84a2 44 128 2>&1 | grep -E "P84E_MODEL|P84E_RUN|P84E_SPLITS|P84E_TOKENS_ALL|P84E_RESTORED|P84E_STRAY|P84E_DONE|P84E REFUSING|P84R done"
echo "=== gate status ==="
bash /d/npu-gate/gate.sh status
