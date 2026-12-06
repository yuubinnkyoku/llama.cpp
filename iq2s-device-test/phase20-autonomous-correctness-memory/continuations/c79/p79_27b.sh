#!/usr/bin/env bash
# Phase 79 goal 1: two 27B passes on the candidate lib set (IQ3_S enabled), one verbose
# pass for the per-type offload table, and one CPU pass for the reference token ids.
# Wrap with: bash /d/npu-gate/gate.sh with --project 27b -- bash p79_27b.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"

OUT=$HERE/logs bash "$HERE/p79_run.sh" up79 p79a 44 128 | grep -E "P79E_RUN|P79E_SPLITS|P79E_RESTORED|P79E_STRAY|P79R splits|P79R done"
OUT=$HERE/logs V=1 NO_LOGITS=0 bash "$HERE/p79_run.sh" up79 p79b 44 128 | grep -E "P79E_RUN|P79E_SPLITS|P79E_HTENS|P79E_RESTORED|P79E_STRAY|P79R splits|P79R done"
OUT=$HERE/logs NO_LOGITS=0 bash "$HERE/p79_run.sh" up79 p79cpu 0 128 | grep -E "P79E_RUN|P79E_SPLITS|P79E_OUT|P79E_STRAY|P79R splits|P79R done"
echo P79_27B_DONE
