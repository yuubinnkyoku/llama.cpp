#!/bin/bash
# Phase 74: 64-step quality gate for the GSQ model (device CPU reference vs HTP).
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
run() { # tag override steps
  echo "== run $1 $2 $3"
  $A shell "MODEL=$M NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=$2 sh $B/p62_probe.sh gsqq_$1 $3 48 HTP0:0" >/dev/null 2>&1
  echo "rc=$?"
  $A shell "grep -a -E 'RESULT forwards|TOKEN step 0' $B/runs/gsqq_$1/stdout.txt; grep -a 'model buffer size' $B/runs/gsqq_$1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/gsqq_$1/manifest.txt"
}
run wcpu override-down-cpu.txt 8
run cpu override-down-cpu.txt 64
run whtp override-inkling.txt 8
run htp override-inkling.txt 64
D=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/q64gsq
mkdir -p "$D"
$A pull $B/runs/gsqq_cpu/logits.f32 "$D/cpu64.f32" >/dev/null 2>&1
$A pull $B/runs/gsqq_htp/logits.f32 "$D/htp64.f32" >/dev/null 2>&1
python D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/gate.py "$D/cpu64.f32" "$D/htp64.f32" 2>&1 | head -8
echo "== done"