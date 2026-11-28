#!/bin/bash
# Phase 74/75 probe: can the GSQ gate/up be placed on HTP? LOAD_ONLY with override-up-6.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A push "D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/p62_probe.sh" $B/p62_probe.sh >/dev/null
echo "== LOAD_ONLY override-up-6"
$A shell "MODEL=$M LOAD_ONLY=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-up-6.txt sh $B/p62_probe.sh gsq_up6 1 48 HTP0:0"
echo "== records"
$A shell "grep -a 'model buffer size' $B/runs/gsq_up6/stderr.txt | grep -a HTP | head -2; grep -a 'gate_up' $B/runs/gsq_up6/stderr.txt | grep -a 'CPU instead' | head -3"
echo "== done"