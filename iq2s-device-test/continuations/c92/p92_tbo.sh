#!/system/bin/sh
# Phase 92: test-backend-ops with GGML_HEXAGON_MM_W8A8_N1 toggled, cap/tz logged.
#   p92_tbo.sh <tag> <mode> <n1> <filter>
#     mode = test | perf, n1 = 0 | 1 (env), filter = params regex
set -u
D=/data/local/tmp/c89
TAG=${1:?tag required}
MODE=${2:-test}
N1=${3:-0}
FILTER=${4:-type_a=tq1_0,}
OUT=$D/tbo92-$TAG
rm -rf "$OUT"; mkdir -p "$OUT"

export LD_LIBRARY_PATH=$D
export GGML_HEXAGON_MM_W8A8_N1=$N1

tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }
cap0() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null; }
cap6() { cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null; }

echo "P92T start tag $TAG mode $MODE n1 $N1 filter $FILTER uptime $(cut -d' ' -f1 /proc/uptime) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cap0) cap6max $(cap6) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $(tz) $(tzlist)" > "$OUT/run.txt"

S0=$(date +%s)
$D/test-backend-ops $MODE -o MUL_MAT -b HTP0 -p "$FILTER" > "$OUT/out.txt" 2>&1 &
PID=$!
TMAX=0
CSUM=0
CN=0
CMAX=0
while kill -0 "$PID" 2>/dev/null; do
    T=$(tz)
    if [ -n "${T:-}" ] && [ "$T" -gt "$TMAX" ]; then TMAX=$T; fi
    C=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)
    if [ -n "${C:-}" ]; then CSUM=$((CSUM + C)); CN=$((CN + 1)); if [ "$C" -gt "$CMAX" ]; then CMAX=$C; fi; fi
    sleep 2
done
wait "$PID"
RC=$?
S1=$(date +%s)

echo "P92T end tag $TAG rc $RC wall_s $((S1 - S0)) mem_avail $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cap0max $(cap0) cap6max $(cap6) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) tzmax $TMAX cur0avg $((CN > 0 ? CSUM / CN : 0)) cur0maxsample $CMAX $(tzlist)" >> "$OUT/run.txt"
cat "$OUT/run.txt"
echo "--- results ---"
grep -aE "tests passed|backends passed|us/run|FAIL|not supported" "$OUT/out.txt" | head -60
echo "P92T_DONE $TAG"
