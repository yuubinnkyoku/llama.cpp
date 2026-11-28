#!/bin/bash
# Phase 74 path C: push the Q4_0-requantized GSQ model and LOAD_ONLY.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
SRC=D:/models/inkling2/gsq/Q2_K_XL_q4down.gguf
$A shell "df -h /data | tail -1"
$A push "$SRC" $B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf
$A shell "ls -l $B/models/ | tail -3; sha256sum $B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf"
echo "== LOAD_ONLY q4down"
MODEL=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf LOAD_ONLY=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsq4_load 1 48 HTP0:0
echo "== records"
$A shell "tail -8 $B/runs/gsq4_load/manifest.txt; grep -a -E 'model buffer size|using CPU instead' $B/runs/gsq4_load/stderr.txt | tail -12"
echo "== done"