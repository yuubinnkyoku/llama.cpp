#!/system/bin/sh
# Phase 104 llama-cli wrapper: LFM3 HTP, optional DFlash2 drafter, same guard as c97.
set -u

BIN=${BIN:-/data/local/tmp/c112/bin}
OUTROOT=/data/local/tmp/c112/runs
TAG=${1:?tag required}
MODEL=${2:?model required}
PROMPT_FILE=${3:?prompt file required}
DRAFT=${DRAFT:-}
CTX=${CTX:-2048}
NP=${NP:-128}
EXTRA_ARGS=${EXTRA_ARGS:-}
MAX_SEC=${MAX_SEC:-3600}
SW_LIMIT_PAGES=${SW_LIMIT_PAGES:-2097152}
OUT=$OUTROOT/$TAG
test ! -e "$OUT" || exit 1
mkdir -p "$OUT"
export LD_LIBRARY_PATH=$BIN

cap0() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null; }
tz0() { cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null; }
tzmax() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
swapfree() { awk '/^SwapFree:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }

PROMPT=$(cat "$PROMPT_FILE")
PROMPT_SHA=$(sha256sum "$PROMPT_FILE" | awk '{print $1}')
C0=$(cap0); T0=$(tz0); TM0=$(tzmax); M0=$(memavail); SF0=$(swapfree); SW0=$(pswpout)
echo "C112C start tag $TAG model $MODEL prompt_file $PROMPT_FILE prompt_sha $PROMPT_SHA ctx $CTX np $NP draft $DRAFT extra $EXTRA_ARGS uptime $(cut -d' ' -f1 /proc/uptime) cap0 $C0 tz0 $T0 tzmax $TM0 mem_avail $M0 swapfree $SF0 pswpout $SW0" > "$OUT/run.txt"

set -- -m "$MODEL" -ngl 99 -c "$CTX" -n "$NP" --temp 0 -p "$PROMPT" -st --perf -v
[ -n "$DRAFT" ] && set -- "$@" -md "$DRAFT"
[ -n "$EXTRA_ARGS" ] && set -- "$@" $EXTRA_ARGS

S0=$(date +%s)
"$BIN/llama-cli" "$@" > "$OUT/out.txt" 2> "$OUT/err.txt" &
PID=$!
PEAK=0
TMAX=$T0
CMIN=0
CMAX=0
KILLED=0
GUARDED=0
while kill -0 "$PID" 2>/dev/null; do
    H=$(awk '/^VmHWM:/{print $2}' "/proc/$PID/status" 2>/dev/null)
    if [ -n "${H:-}" ] && [ "$H" -gt "$PEAK" ]; then PEAK=$H; fi
    T=$(tzmax)
    if [ -n "${T:-}" ] && [ "$T" -gt "$TMAX" ]; then TMAX=$T; fi
    C=$(cap0)
    if [ -n "${C:-}" ]; then
        if [ "$CMIN" -eq 0 ] || [ "$C" -lt "$CMIN" ]; then CMIN=$C; fi
        if [ "$C" -gt "$CMAX" ]; then CMAX=$C; fi
    fi
    SW=$(pswpout)
    if [ -n "${SW:-}" ] && [ $((SW - SW0)) -gt "$SW_LIMIT_PAGES" ]; then
        echo "C112C guard swap_delta_pages $((SW - SW0)) > $SW_LIMIT_PAGES mem_avail $(memavail) swapfree $(swapfree) stopping own test pid $PID"
        echo "C112C guard swap_delta_pages $((SW - SW0)) > $SW_LIMIT_PAGES" > "$OUT/guard.txt"
        kill "$PID" 2>/dev/null
        GUARDED=1
        break
    fi
    NOW=$(date +%s)
    if [ $((NOW - S0)) -ge "$MAX_SEC" ]; then
        echo "C112C guard max_sec elapsed=$((NOW - S0)) stopping own test pid $PID"
        kill "$PID" 2>/dev/null
        KILLED=1
        break
    fi
    sleep 2
done
wait "$PID"
RC=$?
S1=$(date +%s)
C1=$(cap0); T1=$(tz0); TM1=$(tzmax); M1=$(memavail); SF1=$(swapfree); SW1=$(pswpout)
echo "C112C end tag $TAG rc $RC wall_s $((S1 - S0)) killed $KILLED guarded $GUARDED peak_rss_kb $PEAK cap0 $C1 cap0min $CMIN cap0maxsample $CMAX tz0 $T1 tzmax $TM1 tzmaxmaxsample $TMAX mem_avail $M1 swapfree $SF1 pswpout $SW1 swap_delta_pages $((SW1 - SW0))" >> "$OUT/run.txt"
cat "$OUT/run.txt"
echo "--- stdout ---"
cat "$OUT/out.txt"
echo "--- perf/acceptance ---"
grep -E 'prompt eval time|eval time|total time|llama_perf|draft acceptance|acc per pos|statistics|#calls|#acc|mean acc' "$OUT/err.txt" 2>/dev/null | tail -80
echo "--- graph ---"
grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/err.txt" 2>/dev/null | sort -u | tr '\n' '|'
echo
echo "--- HTP0 buffers ---"
grep -E 'HTP0.*(compute buffer|graph|reserve)' "$OUT/err.txt" 2>/dev/null | sort -u | head -20
echo "--- errors ---"
grep -icE 'dspqueue|Aborted|fatal|error: failed|ggml_assert' "$OUT/err.txt" 2>/dev/null || true
tail -15 "$OUT/err.txt" 2>/dev/null
echo "C112C_DONE tag $TAG rc $RC"
exit "$RC"

