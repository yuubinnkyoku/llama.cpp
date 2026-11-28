#!/bin/bash
# Phase 74 follow-up: alternating thread A/B for the GSQ decode (thermal drift control).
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
run() { # tag dec batch
  echo "== $1 decode=$2 batch=$3"
  $A shell "P44_NTHREADS=$2 P44_NTHREADS_BATCH=$3 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqab_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'THREADS|RESULT forwards' $B/runs/gsqab_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqab_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqab_$1/manifest.txt"
}
run a1 6 6
run b1 8 8
run c1 8 6
run c2 8 6
run b2 8 8
run a2 6 6
echo "== done"