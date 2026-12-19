#!/system/bin/sh
# Phase 91: one decode-only llama-bench pass with cap/temp logging.
#   p91_bench1.sh <tag> <reps> <ngl>
# NP=0 (default) makes llama-bench skip the pp tests, so only tg runs.
# HTIM=1 exports GGML_HEXAGON_HOST_TIMING=1 for the instrumented host-side run.
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
TAG=${1:?tag required}
R=${2:-1}
NG=${3:-65}
NP=${NP:-0}
NT=${NT:-128}
OUT=$D/run-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_PROFILE=${PROFILE:-0}
export GGML_HEXAGON_VERBOSE=${VERB:-0}
if [ "${HTIM:-0}" = "1" ]; then export GGML_HEXAGON_HOST_TIMING=1; fi
if [ "${W8A8_N1:-0}" = "1" ]; then export GGML_HEXAGON_MM_W8A8_N1=1; fi

# zones 55/56 report a constant 105000 that is not a body temperature, so scan 0..54 only
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }
cap0() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null; }
cap6() { cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null; }

echo "P92B start tag $TAG r $R ngl $NG p $NP n $NT htim ${HTIM:-0} uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cap0) cap6max $(cap6) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz) $(tzlist)" > "$OUT/run.txt"

S0=$(date +%s)
$D/llama-bench -m "$M" -ngl "$NG" -p "$NP" -n "$NT" -r "$R" -o md > "$OUT/bench.txt" 2> "$OUT/bench.err" &
PID=$!
PEAK=0
TMAX=0
CSUM=0
CN=0
CMAX=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    T=$(tz)
    if [ -n "${T:-}" ] && [ "$T" -gt "$TMAX" ]; then TMAX=$T; fi
    C=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)
    if [ -n "${C:-}" ]; then CSUM=$((CSUM + C)); CN=$((CN + 1)); if [ "$C" -gt "$CMAX" ]; then CMAX=$C; fi; fi
    sleep 2
done
wait "$PID"
RC=$?
S1=$(date +%s)

echo "P92B end tag $TAG rc $RC wall_s $((S1 - S0)) peak_rss_kb $PEAK mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cap0) cap6max $(cap6) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $TMAX cur0avg $((CN > 0 ? CSUM / CN : 0)) cur0maxsample $CMAX cur0n $CN $(tzlist)" >> "$OUT/run.txt"
cat "$OUT/run.txt"
echo "--- bench ---"
cat "$OUT/bench.txt"
echo "--- err highlights ---"
grep -E "graph: nodes|graph reallocation|offloaded|error|failed|abort" "$OUT/bench.err" | tail -6
echo "P92B repack_total $(grep -oE 'rt-repack total n-tensors [0-9]+ bytes [0-9]+ time [0-9.]+ s' "$OUT/bench.err" | head -1)"
echo "P92B htim_lines $(grep -c HOSTTIMING "$OUT/bench.err" 2>/dev/null)"
echo "P92B_DONE $TAG"
