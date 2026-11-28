#!/bin/bash
# Phase 74: split thread counts (decode 8, prefill 6) with the new probe.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A push "$D/decode-probe-new" $B/new-decode-probe >/dev/null
$A shell "cp $B/libs/decode-probe $B/libs/decode-probe-prev; cp $B/new-decode-probe $B/libs/decode-probe; chmod 755 $B/libs/decode-probe; sha256sum $B/libs/decode-probe"
echo "== prefill 512 (decode 8, batch 6)"
$A shell "P44_NTHREADS=8 P44_NTHREADS_BATCH=6 MODEL=$M PT=512 TWO_PHASE=1 NOLOGITS=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqs_p512 1 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "grep -a -E 'THREADS|PREFILL|RESULT forwards' $B/runs/gsqs_p512/stdout.txt; grep -a 'model buffer size' $B/runs/gsqs_p512/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqs_p512/manifest.txt"
echo "== decode 32 (decode 8, batch 6)"
$A shell "P44_NTHREADS=8 P44_NTHREADS_BATCH=6 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqs_d32 32 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "grep -a -E 'THREADS|PREFILL|RESULT forwards' $B/runs/gsqs_d32/stdout.txt; grep -a swap_total $B/runs/gsqs_d32/manifest.txt"
echo "== hash"
$A shell "P44_NTHREADS=8 P44_NTHREADS_BATCH=6 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqs_h 4 48 HTP0:0" >/dev/null 2>&1
$A shell "sha256sum $B/runs/gsqs_h/logits.f32; grep -a 'TOKEN step 0' $B/runs/gsqs_h/stdout.txt"
echo "== done"