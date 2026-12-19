#!/system/bin/sh
# Phase 89: separate the model load time, the context load time and the TQ1_0
# runtime repack time. llama-completion prints the perf summary at exit, which
# has "load time" = context creation; the repack of the tiled weights happens
# inside that, and the new rt-repack total log line isolates it.
#   p89_load.sh <tag> <ngl>
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
NG=${2:-44}
OUT=$D/load-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_VERBOSE=${VERB:-1}

# zones 55/56 report a constant 105000 that is not a body temperature, skip them
tz() { for z in $(ls -d /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -55); do cat "$z" 2>/dev/null; done | sort -n | tail -1; }

echo "P89L start tag $TAG ngl $NG uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) tzmax $(tz)" > "$OUT/run.txt"

S0=$(date +%s)
# -v: the rt-repack total line and the llama graph/splits lines are INFO, the
# default log level of the new common logger drops them
$D/llama-completion -m "$M" -ngl "$NG" -c 64 -n 1 -no-cnv -v -p "a" > "$OUT/cli.out" 2> "$OUT/cli.err" &
PID=$!
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    sleep 2
done
wait "$PID"
RC=$?
S1=$(date +%s)

echo "P89L end tag $TAG rc $RC wall_s $((S1 - S0)) peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) tzmax $(tz)" >> "$OUT/run.txt"
cat "$OUT/run.txt"
echo "--- perf lines ---"
grep -E "load time|prompt eval time|eval time|total time" "$OUT/cli.err" | sed 's/^/P89L /'
echo "P89L repack_tensors $(grep -c 'rt-repack' "$OUT/cli.err")"
echo "P89L repack_bytes $(grep -oE 'size [0-9]+' "$OUT/cli.err" | awk '{s+=$2} END {print s+0}')"
echo "P89L repack_total $(grep -oE 'rt-repack total n-tensors [0-9]+ bytes [0-9]+ time [0-9.]+ s' "$OUT/cli.err" | head -1)"
echo "P89L splits $(grep -oE 'splits = [0-9]+' "$OUT/cli.err" | head -1)"
echo "P89L tnodes $(grep -oE 'llm_load_tensors: offloaded [0-9]+/[0-9]+ layers to GPU' "$OUT/cli.err" | head -1)"
echo "P89L errors $(grep -icE 'error|abort|failed' "$OUT/cli.err")"
grep -iE "error|abort|failed" "$OUT/cli.err" | head -5 | sed 's/^/P89L_ERR /'
echo "P89L_DONE $TAG"
