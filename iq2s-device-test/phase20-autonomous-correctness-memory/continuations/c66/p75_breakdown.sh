#!/bin/bash
# Phase 75 task 1: decode breakdown with GGML_SCHED_SPLIT_TIMING (GSQ default config).
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
M=$B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
FG=$($A shell "dumpsys activity activities 2>/dev/null | sed -n 's/.*topResumedActivity=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1" | tr -d '\r')
echo "FG=$FG"
for p in net.waterfox.android.release dev.shiggy.cord com.google.android.googlequicksearchbox com.kazumaproject.markdownhelperkeyboard.npu com.kazumaproject.markdownhelperkeyboard com.android.vending jp.nicovideo.android com.facebook.aura com.android.chrome app.morphe.android.youtube com.google.android.apps.photos org.mozilla.fenix com.google.android.apps.messaging jp.naver.line.android org.torproject.vpn com.twitter.android.piko; do
  [ -n "$FG" ] && [ "$p" = "$FG" ] && continue
  $A shell "am force-stop $p" >/dev/null 2>&1
done
$A shell "am kill-all >/dev/null 2>&1; sleep 2; am kill-all >/dev/null 2>&1; sync; sleep 4; grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
echo "== warmup"
$A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p75_warm 8 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards' $B/runs/p75_warm/stdout.txt; grep -a swap_total $B/runs/p75_warm/manifest.txt"
echo "== breakdown 16 steps"
$A shell "P44_NTHREADS=8 GGML_SCHED_SPLIT_TIMING=1 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p75_split 16 48 HTP0:0" >/dev/null 2>&1
echo "rc=$?"
$A shell "grep -a -E 'RESULT forwards' $B/runs/p75_split/stdout.txt; grep -a 'model buffer size' $B/runs/p75_split/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/p75_split/manifest.txt"
echo "== split lines count"
$A shell "grep -a -c 'ggml-sched-split' $B/runs/p75_split/stderr.txt; grep -a -c 'ggml-sched-wait' $B/runs/p75_split/stderr.txt"
echo "== done"