#!/bin/bash
# Phase 75: IQ2 ID kernel with the VTCM gather enabled (decode A/B).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
run() { # tag idflag gather
  echo "== $1 id=$2 gather=$3"
  $A shell "P44_NTHREADS=8 GGML_HEXAGON_ID_IQ2=$2 GGML_HEXAGON_IQ2S_GATHER=$3 LIBDIR=$B/variant-iq2 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh iq2g_$1 32 48 HTP0:0" >/dev/null 2>&1
  echo "rc=$?"
  $A shell "grep -a -E 'RESULT forwards' $B/runs/iq2g_$1/stdout.txt; grep -a 'model buffer size' $B/runs/iq2g_$1/stderr.txt | grep -a HTP; grep -a -c 'dsp-error' $B/runs/iq2g_$1/stderr.txt; grep -a swap_total $B/runs/iq2g_$1/manifest.txt"
}
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
run off1 0 0
sleep 45
run on_g1 1 1
sleep 45
run on_g2 1 1
sleep 45
run off2 0 0
echo "== done"