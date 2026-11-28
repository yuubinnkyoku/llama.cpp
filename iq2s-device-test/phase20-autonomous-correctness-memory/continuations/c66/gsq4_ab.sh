#!/bin/bash
# Phase 74 path C: alternating A/B, original GSQ vs Q4_0-requant down (decode 32, 8 threads).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
MA=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
MB=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
run() { # tag model
  echo "== $1 $2"
  $A shell "P44_NTHREADS=8 MODEL=$2 PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsqab4_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'RESULT forwards' $B/runs/gsqab4_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqab4_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqab4_$1/manifest.txt"
}
run a1 $MA
run b1 $MB
run b2 $MB
run a2 $MA
echo "== done"