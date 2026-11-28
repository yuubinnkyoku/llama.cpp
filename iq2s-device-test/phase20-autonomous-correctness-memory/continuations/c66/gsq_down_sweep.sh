#!/bin/bash
# Phase 74: HTP down-layer count sweep for the GSQ decode (override-down-6 vs default 13).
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
  $A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=$2 sh $B/p62_probe.sh gsqdn_$1 32 48 HTP0:0" >/dev/null 2>&1
  $A shell "grep -a -E 'RESULT forwards' $B/runs/gsqdn_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqdn_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqdn_$1/manifest.txt"
}
run d6a override-down-6.txt
run defa override-inkling.txt
run defb override-inkling.txt
run d6b override-down-6.txt
echo "== done"