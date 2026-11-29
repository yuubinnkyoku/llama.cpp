#!/bin/bash
# Phase 75: tail-skip flag test (variant libs with the patched libllama).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
BLD=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/build-c61-android/bin
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A shell "rm -rf $B/variant-tail; cp -a $B/variant-split $B/variant-tail"
$A push "$BLD/libllama.so" $B/variant-tail/libllama.so >/dev/null
$A shell "sha256sum $B/variant-tail/libllama.so $B/variant-tail/libggml-base.so $B/variant-tail/libggml-hexagon.so | head -4"
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
echo "== flag off replay"
$A shell "P44_NTHREADS=8 LIBDIR=$B/variant-tail MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh ts_off 4 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "sha256sum $B/runs/ts_off/logits.f32 2>/dev/null; grep -a 'TOKEN step 0' $B/runs/ts_off/stdout.txt; grep -a 'model buffer size' $B/runs/ts_off/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/ts_off/manifest.txt"
echo "== flag on replay"
$A shell "P44_NTHREADS=8 GGML_HEXAGON_TAIL_SKIP=1 LIBDIR=$B/variant-tail MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh ts_on 4 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "sha256sum $B/runs/ts_on/logits.f32 2>/dev/null; grep -a 'TOKEN step 0' $B/runs/ts_on/stdout.txt; grep -a 'model buffer size' $B/runs/ts_on/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/ts_on/manifest.txt; grep -a -c 'dsp-error' $B/runs/ts_on/stderr.txt"
echo "== done"