#!/bin/bash
# Phase 74: GSQ replay hash freeze (two runs).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
echo "== placement evidence (load_only run)"
$A shell "grep -a 'ffn_down_exps' $B/runs/gsq_load/stderr.txt | head -30"
for tag in h1 h2; do
  echo "== $tag"
  $A shell "MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh gsq_$tag 4 48 HTP0:0" >/dev/null 2>&1
  $A shell "sha256sum $B/runs/gsq_$tag/logits.f32; grep -a 'model buffer size' $B/runs/gsq_$tag/stderr.txt | grep -a HTP; grep -a 'TOKEN step 0' $B/runs/gsq_$tag/stdout.txt; grep -a swap_total $B/runs/gsq_$tag/manifest.txt"
done
echo "== done"