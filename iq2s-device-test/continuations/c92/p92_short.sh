#!/system/bin/sh
# Phase 92: llama-completion short decode run (greedy, seed 42) for the token/logits check.
#   p92_short.sh <tag> <n1> <ngl> <ntok>
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
N1=${2:-0}
NG=${3:-65}
NT=${4:-24}
OUT=$D/short-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_MM_W8A8_N1=$N1

tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }

echo "P92S start tag $TAG n1 $N1 ngl $NG n $NT uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz)" > "$OUT/run.txt"

$D/llama-completion -m "$M" -ngl "$NG" -c 512 -n "$NT" -no-cnv -s 42 --temp 0 -p "The quick brown fox jumps over the lazy dog." \
    > "$OUT/cli.out" 2> "$OUT/cli.err" &
PID=$!
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    sleep 2
done
wait "$PID"
RC=$?
echo "P92S end tag $TAG rc $RC peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz)" >> "$OUT/run.txt"

cat "$OUT/run.txt"
echo "--- out ---"
cat "$OUT/cli.out"
echo "--- perf ---"
grep -E "load time|prompt eval time|eval time|graphs reused" "$OUT/cli.err" | tail -6
echo "P92S errors $(grep -icE 'error|abort|failed' "$OUT/cli.err")"
echo "P92S_DONE $TAG"
