#!/system/bin/sh
# Phase 91: decode profile via llama-bench (-v, -p 0 -n N -r 1), so the graph is
# the same one the speed run uses (same harness, same n_ops 1706).
#   p91_profbench.sh <tag> <ntokens> <ngl>
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
N=${2:-24}
NG=${3:-65}
OUT=$D/pbench-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_PROFILE=1
export GGML_HEXAGON_VERBOSE=1
if [ "${W8A8_N1:-0}" = "1" ]; then export GGML_HEXAGON_MM_W8A8_N1=1; fi

tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }

echo "P92PB start tag $TAG ngl $NG n $N uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) cap6max $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz)" > "$OUT/run.txt"

$D/llama-bench -m "$M" -ngl "$NG" -p 0 -n "$N" -r 1 -o md -v > "$OUT/bench.txt" 2> "$OUT/bench.err" &
PID=$!
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    sleep 2
done
wait "$PID"
RC=$?

echo "P92PB end tag $TAG rc $RC peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) cap6max $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz)" >> "$OUT/run.txt"

cat "$OUT/run.txt"
echo "--- bench ---"
cat "$OUT/bench.txt"
echo "P92PB lines $(wc -l < "$OUT/bench.err")"
echo "P92PB_DONE $TAG"
