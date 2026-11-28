#!/bin/bash
# Phase 74 follow-up: alternating batch-thread A/B for the GSQ prefill 512.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
run() { # tag batch
  echo "== $1 batch=$2"
  $A shell "P44_NTHREADS=8 P44_NTHREADS_BATCH=$2 MODEL=$M PT=512 TWO_PHASE=1 NOLOGITS=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqpb_$1 1 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'THREADS|PREFILL|RESULT forwards' $B/runs/gsqpb_$1/stdout.txt; grep -a swap_total $B/runs/gsqpb_$1/manifest.txt"
}
run a1 6
run b1 8
run b2 8
run a2 6
echo "== done"