#!/bin/bash
# Phase 75: tail-skip decode A/B (variant libs), 60 s gaps.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
run() { # tag skip
  echo "== $1 skip=$2"
  $A shell "P44_NTHREADS=8 GGML_HEXAGON_TAIL_SKIP=$2 LIBDIR=$B/variant-tail MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh tsab_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'RESULT forwards|TOKEN step 0' $B/runs/tsab_$1/stdout.txt; grep -a swap_total $B/runs/tsab_$1/manifest.txt; grep -a 'model buffer size' $B/runs/tsab_$1/stderr.txt | grep -a HTP"
}
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
run off1 0
sleep 60
run on1 1
sleep 60
run on2 1
sleep 60
run off2 0
echo "== done"