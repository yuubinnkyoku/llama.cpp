#!/system/bin/sh
# Phase 91: decode profile run on the device. -v + GGML_HEXAGON_PROFILE=1 + VERBOSE=1.
#   p91_prof.sh <tag> <ngl> <ntokens>
# This is a separate run from the speed runs: -v costs a lot of host time.
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
NG=${2:-65}
N=${3:-32}
OUT=$D/prof-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_PROFILE=1
export GGML_HEXAGON_VERBOSE=1

tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }

echo "P91P start tag $TAG ngl $NG n $N uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) cap6max $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz) $(tzlist)" > "$OUT/run.txt"

$D/llama-completion -m "$M" -ngl "$NG" -c 512 -n "$N" -no-cnv -v -p "The quick brown fox jumps over the lazy dog." \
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
echo "P91P end tag $TAG rc $RC peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) cap6max $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz) $(tzlist)" >> "$OUT/run.txt"

cat "$OUT/run.txt"
echo "P91P graph $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/cli.err" | head -1)"
echo "P91P repl $(grep -oE 'graph reallocation: nodes = [0-9]+.*splits = [0-9]+' "$OUT/cli.err" | head -1)"
echo "P91P repack_total $(grep -oE 'rt-repack total n-tensors [0-9]+ bytes [0-9]+ time [0-9.]+ s' "$OUT/cli.err" | head -1)"
echo "P91P lines $(wc -l < "$OUT/cli.err") op_prof $(grep -c 'profile-op MUL_MAT\|profile-op .*usec' "$OUT/cli.err")"
echo "P91P perf $(grep -E 'load time|prompt eval time|eval time' "$OUT/cli.err" | sed 's/^ *//' | tr '\n' '|')"
echo "P91P errors $(grep -icE 'error|abort|failed' "$OUT/cli.err")"
echo "P91P_DONE $TAG"
