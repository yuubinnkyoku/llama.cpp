#!/bin/bash
# Phase 74/75: F32 3D MUL_MAT flag test (prefill 512, flag on vs off).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
$A push "$D/mtile-diag/libggml-hexagon-f32_3d.so" $B/f32_3d-hex.so >/dev/null
$A shell "rm -rf $B/variant-f32; cp -a $B/libs $B/variant-f32; cp $B/f32_3d-hex.so $B/variant-f32/libggml-hexagon.so; sha256sum $B/variant-f32/libggml-hexagon.so $B/variant-f32/libggml-htp-v81.so"
run() { # tag libdir flag
  echo "== $1 lib=$2 flag=$3"
  $A shell "P44_NTHREADS=8 GGML_HEXAGON_F32_3D_MM=$3 LIBDIR=$B/$2 MODEL=$M PT=512 TWO_PHASE=1 NOLOGITS=1 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh f32_$1 1 48 HTP0:0" >/dev/null 2>&1
  echo "rc=$?"
  $A shell "grep -a -E 'PREFILL|RESULT forwards' $B/runs/f32_$1/stdout.txt; grep -a 'model buffer size' $B/runs/f32_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/f32_$1/manifest.txt; grep -a -c 'dsp-error' $B/runs/f32_$1/stderr.txt"
}
run off1 libs 0
run on1 variant-f32 1
run on2 variant-f32 1
run off2 libs 0
echo "== done"