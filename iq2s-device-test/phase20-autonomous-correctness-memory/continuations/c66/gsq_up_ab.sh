#!/bin/bash
# Phase 74/75: decode A/B with the gate/up partially on HTP (up-6) vs the default CPU gate/up.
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
run() { # tag override
  echo "== $1 $2"
  $A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=$2 sh $B/p62_probe.sh gsqup_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'RESULT forwards' $B/runs/gsqup_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqup_$1/stderr.txt | grep -a HTP; grep -a 'splits =' $B/runs/gsqup_$1/stderr.txt | head -1; grep -a swap_total $B/runs/gsqup_$1/manifest.txt"
}
run d1 override-inkling.txt
run u1 override-up-6.txt
run u2 override-up-6.txt
run d2 override-inkling.txt
echo "== done"