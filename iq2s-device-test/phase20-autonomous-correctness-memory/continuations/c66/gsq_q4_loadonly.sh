#!/bin/bash
# Phase 74 path C: LOAD_ONLY for the Q4_0-requantized model (model already on device).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf
$A push "D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/p62_probe.sh" $B/p62_probe.sh >/dev/null
$A shell "ls -l $B/p62_probe.sh $M | head -3; sha256sum $M"
echo "== LOAD_ONLY q4down"
$A shell "MODEL=$M LOAD_ONLY=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsq4_load 1 48 HTP0:0"
echo "== records"
$A shell "tail -8 $B/runs/gsq4_load/manifest.txt; grep -a -E 'model buffer size|using CPU instead' $B/runs/gsq4_load/stderr.txt | tail -12"
echo "== done"