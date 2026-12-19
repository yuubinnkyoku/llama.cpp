#!/system/bin/sh
# Phase 89: one llama-bench pass on the device with peak RSS and peak thermal sampling.
#   p89_bench1.sh <tag> <reps> <ngl>
# llama-bench keeps the model between tests and warms up before each measured
# run, so the TQ1_0 repack is paid once, in the warmup, not in the measurement.
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
R=${2:-1}
NG=${3:-44}
NP=${NP:-512}
NT=${NT:-128}
OUT=$D/run-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_PROFILE=${PROFILE:-0}
export GGML_HEXAGON_VERBOSE=${VERB:-0}

# zones 55/56 report a constant 105000 that is not a body temperature, so scan 0..54 only
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }

echo "P89B start tag $TAG r $R ngl $NG p $NP n $NT uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) tzmax $(tz) $(tzlist)" > "$OUT/run.txt"

S0=$(date +%s)
$D/llama-bench -m "$M" -ngl "$NG" -p "$NP" -n "$NT" -r "$R" -o md > "$OUT/bench.txt" 2> "$OUT/bench.err" &
PID=$!
PEAK=0
TMAX=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    T=$(tz)
    if [ -n "${T:-}" ] && [ "$T" -gt "$TMAX" ]; then TMAX=$T; fi
    sleep 2
done
wait "$PID"
RC=$?
S1=$(date +%s)

echo "P89B end tag $TAG rc $RC wall_s $((S1 - S0)) peak_rss_kb $PEAK tzmax $TMAX mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) $(tzlist)" >> "$OUT/run.txt"
cat "$OUT/run.txt"
echo "--- bench ---"
cat "$OUT/bench.txt"
echo "--- err highlights ---"
grep -E "graph: nodes|graph reallocation|offloaded|error|failed|abort" "$OUT/bench.err" | tail -12
echo "P89B repack_tensors $(grep -c 'rt-repack' "$OUT/bench.err")"
echo "P89B repack_total $(grep -oE 'rt-repack total n-tensors [0-9]+ bytes [0-9]+ time [0-9.]+ s' "$OUT/bench.err" | head -1)"
echo "P89B_DONE $TAG"
