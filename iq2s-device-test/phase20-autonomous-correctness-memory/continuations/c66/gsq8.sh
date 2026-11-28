#!/bin/bash
# Phase 74 follow-up: GSQ at 8 threads, prefill 512 and replay hash.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
echo "== prefill 512 t8"
$A shell "P44_NTHREADS=8 MODEL=$M PT=512 TWO_PHASE=1 NOLOGITS=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsq8_p512 1 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "grep -a -E 'PREFILL|RESULT forwards' $B/runs/gsq8_p512/stdout.txt; grep -a 'model buffer size' $B/runs/gsq8_p512/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsq8_p512/manifest.txt"
echo "== hash t8"
$A shell "P44_NTHREADS=8 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsq8_h 4 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "sha256sum $B/runs/gsq8_h/logits.f32; grep -a 'model buffer size' $B/runs/gsq8_h/stderr.txt | grep -a HTP; grep -a 'TOKEN step 0' $B/runs/gsq8_h/stdout.txt"
echo "== done"