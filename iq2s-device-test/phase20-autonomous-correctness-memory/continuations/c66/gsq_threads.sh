#!/bin/bash
# Phase 74 follow-up: thread count effect on the GSQ decode (CPU fallback layers).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
run() { # tag threads override
  echo "== $1 threads=$2 $3"
  $A shell "P44_NTHREADS=$2 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=$3 sh $B/p62_probe.sh gsqt_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'THREADS|RESULT forwards|PREFILL' $B/runs/gsqt_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqt_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqt_$1/manifest.txt"
}
run t8 8 override-inkling.txt
run c8 8 override-down-cpu.txt
run t6b 6 override-inkling.txt
echo "== done"