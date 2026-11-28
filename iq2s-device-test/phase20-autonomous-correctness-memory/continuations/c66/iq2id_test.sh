#!/bin/bash
# Phase 75: IQ2 ID kernel flag test (replay, flag off then on).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A push "$D/mtile-diag/libggml-htp-v81-iq2id.so" $B/iq2id-htp.so >/dev/null
$A push "$D/mtile-diag/libggml-hexagon-iq2id.so" $B/iq2id-hex.so >/dev/null
$A shell "rm -rf $B/variant-iq2; cp -a $B/libs $B/variant-iq2; cp $B/iq2id-htp.so $B/variant-iq2/libggml-htp-v81.so; cp $B/iq2id-hex.so $B/variant-iq2/libggml-hexagon.so; sha256sum $B/variant-iq2/libggml-htp-v81.so $B/variant-iq2/libggml-hexagon.so"
run() { # tag flag
  echo "== $1 flag=$2"
  $A shell "P44_NTHREADS=8 GGML_HEXAGON_ID_IQ2=$2 LIBDIR=$B/variant-iq2 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh iq2_$1 4 48 HTP0:0" >/dev/null 2>&1
  echo "rc=$?"
  $A shell "sha256sum $B/runs/iq2_$1/logits.f32 2>/dev/null; grep -a 'model buffer size' $B/runs/iq2_$1/stderr.txt | grep -a HTP; grep -a 'TOKEN step 0' $B/runs/iq2_$1/stdout.txt; grep -a -c 'dsp-error' $B/runs/iq2_$1/stderr.txt; grep -a swap_total $B/runs/iq2_$1/manifest.txt"
}
run off 0
run on 1
echo "== done"