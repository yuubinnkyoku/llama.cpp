#!/system/bin/sh
# Phase 89: short evidence run on the device. Verbose and profile on, 4 tokens.
# Gives the graph splits, the repack tensor count, and per op profile lines.
#   p89_evid.sh <tag> <ngl>
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
NG=${2:-44}
OUT=$D/evid-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_PROFILE=1
export GGML_HEXAGON_VERBOSE=1

# zones 55/56 report a constant 105000 that is not a body temperature, skip them
tz() { for z in $(ls -d /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -55); do cat "$z" 2>/dev/null; done | sort -n | tail -1; }

echo "P89E start tag $TAG ngl $NG uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) tzmax $(tz)" > "$OUT/run.txt"
$D/llama-completion -m "$M" -ngl "$NG" -c 512 -n 4 -no-cnv -v -p "The quick brown fox jumps over the lazy dog." \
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
echo "P89E end tag $TAG rc $RC peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) tzmax $(tz)" >> "$OUT/run.txt"

cat "$OUT/run.txt"
echo "P89E graph $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/cli.err" | head -1)"
echo "P89E reps_allocated $(grep -oE 'graph reallocation: nodes = [0-9]+, splits = [0-9]+' "$OUT/cli.err" | head -1)"
echo "P89E repack_tensors $(grep -c 'rt-repack' "$OUT/cli.err") repack_tq1_0 $(grep -c 'rt-repack .*tq1_0' "$OUT/cli.err")"
echo "P89E repack_bytes $(grep -oE 'rt-repack .*size [0-9]+' "$OUT/cli.err" | grep -oE 'size [0-9]+' | awk '{s+=$2} END {print s+0}')"
echo "P89E repack_total $(grep -oE 'rt-repack total n-tensors [0-9]+ bytes [0-9]+ time [0-9.]+ s' "$OUT/cli.err" | head -1)"
echo "P89E tq1_0_prof $(grep -c 'profile-op .*tq1_0' "$OUT/cli.err")"
echo "P89E tq1_0_usec $(grep 'profile-op .*tq1_0' "$OUT/cli.err" | grep -oE 'usec [0-9]+' | awk '{s+=$2; n++} END {print "n " n+0 " total_usec " s+0}')"
echo "P89E op_usec $(grep -oE 'profile-op [A-Za-z_0-9]+\|[^|]*\|[0-9,]+[^|]*\|[^|]*' "$OUT/cli.err" | sed 's/|usec.*//' | sort | uniq -c | sort -rn | head -10 | tr '\n' '|')"
echo "P89E perf $(grep -E 'load time|prompt eval time|eval time' "$OUT/cli.err" | sed 's/^ *//' | tr '\n' '|')"
echo "P89E errors $(grep -icE 'error|abort|failed' "$OUT/cli.err")"
echo "P89E_DONE $TAG"
