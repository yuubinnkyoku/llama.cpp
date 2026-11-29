#!/bin/bash
# Phase 75: 64-step tail-skip quality (flag off vs on, same variant libs).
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
  $A shell "P44_NTHREADS=8 GGML_HEXAGON_TAIL_SKIP=$2 LIBDIR=$B/variant-tail MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh tsq_$1 64 48 HTP0:0" >/dev/null 2>&1
  echo "rc=$?"
  $A shell "grep -a -E 'RESULT forwards|TOKEN step 0' $B/runs/tsq_$1/stdout.txt; grep -a swap_total $B/runs/tsq_$1/manifest.txt; grep -a 'model buffer size' $B/runs/tsq_$1/stderr.txt | grep -a HTP"
}
run off 0
run on 1
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/q64ts
mkdir -p "$D"
$A pull $B/runs/tsq_off/logits.f32 "$D/off.f32" >/dev/null 2>&1
$A pull $B/runs/tsq_on/logits.f32 "$D/on.f32" >/dev/null 2>&1
python D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/gate.py "$D/off.f32" "$D/on.f32" 2>&1 | head -8
echo "== done"