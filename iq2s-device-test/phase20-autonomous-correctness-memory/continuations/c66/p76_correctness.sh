#!/bin/bash
# Phase 76: correctness-only consolidation (hash x2 + 64-step quality), relaxed swap guard.
# Speed numbers are NOT taken from this run (memory pressure from another project).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
L=1500000
echo "== mem"
$A shell "grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
echo "== hash h1"
$A shell "SWAP_LIMIT=$L P44_NTHREADS=8 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76c_h1 4 48 HTP0:0" >/dev/null 2>&1
$A shell "sha256sum $B/runs/p76c_h1/logits.f32 2>/dev/null; grep -a 'TOKEN step 0' $B/runs/p76c_h1/stdout.txt; grep -a 'model buffer size' $B/runs/p76c_h1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/p76c_h1/manifest.txt"
echo "== hash h2"
$A shell "SWAP_LIMIT=$L P44_NTHREADS=8 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76c_h2 4 48 HTP0:0" >/dev/null 2>&1
$A shell "sha256sum $B/runs/p76c_h2/logits.f32 2>/dev/null; grep -a swap_total $B/runs/p76c_h2/manifest.txt"
echo "== quality cpu 64 (relaxed)"
$A shell "SWAP_LIMIT=$L P44_NTHREADS=8 MODEL=$M NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-down-cpu.txt sh $B/p62_probe.sh p76c_cpu 64 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards|TOKEN step 0' $B/runs/p76c_cpu/stdout.txt; grep -a 'model buffer size' $B/runs/p76c_cpu/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/p76c_cpu/manifest.txt"
echo "== quality htp 64 (relaxed)"
$A shell "SWAP_LIMIT=$L P44_NTHREADS=8 MODEL=$M NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76c_htp 64 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards|TOKEN step 0' $B/runs/p76c_htp/stdout.txt; grep -a 'model buffer size' $B/runs/p76c_htp/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/p76c_htp/manifest.txt"
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/q64p76
mkdir -p "$D"
$A pull $B/runs/p76c_cpu/logits.f32 "$D/cpu64.f32" >/dev/null 2>&1
$A pull $B/runs/p76c_htp/logits.f32 "$D/htp64.f32" >/dev/null 2>&1
python D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/gate.py "$D/cpu64.f32" "$D/htp64.f32" 2>&1 | head -8
echo "== done"