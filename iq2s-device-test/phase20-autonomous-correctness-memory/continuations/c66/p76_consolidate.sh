#!/bin/bash
# Phase 76 consolidation: hash x2, decode x4 (median), prefill 512, all on standard libs.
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
for p in net.waterfox.android.release dev.shiggy.cord com.google.android.googlequicksearchbox com.kazumaproject.markdownhelperkeyboard.npu com.kazumaproject.markdownhelperkeyboard com.android.vending jp.nicovideo.android com.facebook.aura com.android.chrome app.morphe.android.youtube com.google.android.apps.photos org.mozilla.fenix com.google.android.apps.messaging jp.naver.line.android org.torproject.vpn com.twitter.android.piko ai.mistral.chat jp.or.jmc.jisoumaps.tokyo io.dioide.aerium com.google.android.gms; do
  [ -n "$FG" ] && [ "$p" = "$FG" ] && continue
  $A shell "am force-stop $p" >/dev/null 2>&1
done
$A shell "am kill-all >/dev/null 2>&1; sleep 2; am kill-all >/dev/null 2>&1; sync; sleep 4; grep -E '^(MemAvailable|SwapFree):' /proc/meminfo"
echo "== hash h1"
$A shell "P44_NTHREADS=8 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_h1 4 48 HTP0:0" >/dev/null 2>&1
$A shell "sha256sum $B/runs/p76_h1/logits.f32; grep -a 'TOKEN step 0' $B/runs/p76_h1/stdout.txt; grep -a 'model buffer size' $B/runs/p76_h1/stderr.txt | grep -a HTP; grep -a swap_total $B/runs/p76_h1/manifest.txt"
echo "== hash h2"
$A shell "P44_NTHREADS=8 MODEL=$M REPLAY=$B/replay4.txt NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_h2 4 48 HTP0:0" >/dev/null 2>&1
$A shell "sha256sum $B/runs/p76_h2/logits.f32; grep -a swap_total $B/runs/p76_h2/manifest.txt"
echo "== decode d1"
$A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_d1 32 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards' $B/runs/p76_d1/stdout.txt; grep -a swap_total $B/runs/p76_d1/manifest.txt; grep -a 'splits =' $B/runs/p76_d1/stderr.txt | head -1"
sleep 60
echo "== decode d2"
$A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_d2 32 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards' $B/runs/p76_d2/stdout.txt; grep -a swap_total $B/runs/p76_d2/manifest.txt"
sleep 60
echo "== decode d3"
$A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_d3 32 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards' $B/runs/p76_d3/stdout.txt; grep -a swap_total $B/runs/p76_d3/manifest.txt"
sleep 60
echo "== decode d4"
$A shell "P44_NTHREADS=8 MODEL=$M PT=5 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_d4 32 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'RESULT forwards' $B/runs/p76_d4/stdout.txt; grep -a swap_total $B/runs/p76_d4/manifest.txt"
sleep 60
echo "== prefill p1"
$A shell "P44_NTHREADS=8 MODEL=$M PT=512 TWO_PHASE=1 NOLOGITS=1 P44_NTHREADS_BATCH=8 NB=32 NUB=32 FA_SELECT=1 DMA64=0 SMALLMM=0 OVERRIDE=override-inkling.txt sh $B/p62_probe.sh p76_p1 1 48 HTP0:0" >/dev/null 2>&1
$A shell "grep -a -E 'PREFILL|RESULT forwards' $B/runs/p76_p1/stdout.txt; grep -a swap_total $B/runs/p76_p1/manifest.txt; grep -a 'model buffer size' $B/runs/p76_p1/stderr.txt | grep -a HTP"
echo "== state"
$A shell "uptime; grep -E '^(MemAvailable|SwapFree):' /proc/meminfo; df -h /data | tail -1; pidof decode-probe"
echo "== done"