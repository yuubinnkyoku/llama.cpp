#!/bin/bash
# Phase 75 task 1: split timing breakdown (SPLIT_TIMING=1 for the probe script).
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
echo "== breakdown 8 steps, SPLIT_TIMING=1"
$A shell "P44_NTHREADS=8 SWAP_LIMIT=1200000 SPLIT_TIMING=1 LIBDIR=$B/variant-split MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p75t 8 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "grep -a -E 'RESULT forwards' $B/runs/p75t/stdout.txt; grep -a swap_total $B/runs/p75t/manifest.txt; grep -a -c 'ggml-sched-split' $B/runs/p75t/stderr.txt; grep -a -c 'ggml-sched-wait' $B/runs/p75t/stderr.txt"
echo "== done"