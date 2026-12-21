#!/system/bin/sh
set -u

ROOT=/data/local/tmp/llada
LIB="$ROOT/lib"
BIN="$ROOT/bin/llada-token-probe"
MODEL="${MODEL_PATH:-$ROOT/models/iLLaDA-8B-Instruct-Q4_0.gguf}"
CTX="${CTX:-128}"
ALG="${DIFF_ALGORITHM:-4}"

if [ "$#" -lt 5 ]; then
    echo "usage: $0 TAG NGL STEPS UB PROMPT" >&2
    exit 2
fi

TAG="$1"
NGL="$2"
STEPS="$3"
UB="$4"
PROMPT="$5"
shift 5
OUTBASE="$ROOT/results/$TAG"
LOG="$OUTBASE.log"
JSON="$OUTBASE.json"
MET="$OUTBASE.metrics.txt"

export LD_LIBRARY_PATH="$LIB"
export LLADA_PROBE_OUT="$JSON"

rm -f "$JSON" "$LOG" "$MET"
echo "[run] tag=$TAG ngl=$NGL steps=$STEPS ub=$UB prompt=$PROMPT"
echo "[run] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

mem_before_kb="$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
swapfree_before_kb="$(awk '/^SwapFree:/{print $2}' /proc/meminfo)"
pswpout_before="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
start_ms="$(awk '{printf "%.0f", $1 * 1000}' /proc/uptime)"

"$BIN" -m "$MODEL" -p "$(cat "$ROOT/prompts/$PROMPT.txt")" -ngl "$NGL" -t 16 -c "$CTX" -b "$UB" -ub "$UB" \
    --diffusion-block-length 32 --diffusion-steps "$STEPS" --diffusion-algorithm "$ALG" \
    --temp 0 --top-k 0 --top-p 1.0 --seed 1234 "$@" >"$LOG" 2>&1 &
pid=$!

peak_swap_kb=0
peak_rss_kb=0
min_avail_kb="$mem_before_kb"
while kill -0 "$pid" 2>/dev/null; do
    if [ -r "/proc/$pid/status" ]; then
        swap_kb="$(awk '/^VmSwap:/{print $2}' "/proc/$pid/status" 2>/dev/null)"
        rss_kb="$(awk '/^VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null)"
        if [ -n "$swap_kb" ] && [ "$swap_kb" -gt "$peak_swap_kb" ]; then peak_swap_kb="$swap_kb"; fi
        if [ -n "$rss_kb" ] && [ "$rss_kb" -gt "$peak_rss_kb" ]; then peak_rss_kb="$rss_kb"; fi
    fi
    sleep 1
done
wait "$pid"
rc=$?

end_ms="$(awk '{printf "%.0f", $1 * 1000}' /proc/uptime)"
mem_after_kb="$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
swapfree_after_kb="$(awk '/^SwapFree:/{print $2}' /proc/meminfo)"
pswpout_after="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
wall_ms="$((end_ms - start_ms))"

cat >"$MET" <<EOF
tag=$TAG
rc=$rc
ngl=$NGL
steps=$STEPS
ub=$UB
prompt=$PROMPT
wall_ms=$wall_ms
mem_before_kb=$mem_before_kb
mem_after_kb=$mem_after_kb
swapfree_before_kb=$swapfree_before_kb
swapfree_after_kb=$swapfree_after_kb
pswpout_before=$pswpout_before
pswpout_after=$pswpout_after
peak_swap_kb=$peak_swap_kb
peak_rss_kb=$peak_rss_kb
EOF

echo "--- metrics"
cat "$MET"
echo "--- header"
head -n 12 "$LOG"
echo "--- tail"
tail -n 18 "$LOG"
exit "$rc"
