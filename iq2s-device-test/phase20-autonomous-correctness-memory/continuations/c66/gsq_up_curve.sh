#!/bin/bash
# Phase 74/75: up-N LOAD_ONLY curve for the GSQ (N=12, 24).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A push "D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/p62_probe.sh" $B/p62_probe.sh >/dev/null
echo "== mem before"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
for ov in override-up-12.txt override-up-24.txt; do
  tag=$(echo $ov | sed 's/override-up-//; s/.txt//')
  echo "== LOAD_ONLY $ov"
  $A shell "MODEL=$M LOAD_ONLY=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=$ov sh $B/p62_probe.sh gsq_upN$tag 1 48 HTP0:0"
  $A shell "grep -a 'model buffer size' $B/runs/gsq_upN$tag/stderr.txt | grep -a HTP | head -2; tail -6 $B/runs/gsq_upN$tag/manifest.txt"
done
echo "== done"