#!/system/bin/sh
set -u

ROOT=/data/local/tmp/llada
LIB="$ROOT/lib"
BIN="$ROOT/bin/llada-token-probe"
CTX="${CTX:-192}"
BATCH="${BATCH:-160}"

if [ "$#" -lt 8 ]; then
    echo "usage: $0 TAG MODEL UB BLOCK STEPS ALG SKIP PROMPTFILE [extra...]" >&2
    exit 2
fi

TAG="$1"
MODEL="$2"
UB="$3"
BLOCK="$4"
STEPS="$5"
ALG="$6"
SKIP="$7"
PROMPTFILE="$8"
shift 8

OUTBASE="$ROOT/results/$TAG"
LOG="$OUTBASE.log"
JSON="$OUTBASE.json"
MET="$OUTBASE.metrics.txt"

export LD_LIBRARY_PATH="$LIB"
export LLADA_PROBE_OUT="$JSON"

rm -f "$JSON" "$LOG" "$MET"
echo "[w84run] tag=$TAG ngl=33 steps=$STEPS ub=$UB block=$BLOCK algorithm=$ALG skip=$SKIP prompt_file=$PROMPTFILE"

mem_before_kb="$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
swapfree_before_kb="$(awk '/^SwapFree:/{print $2}' /proc/meminfo)"
pswpout_before="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
start_ms="$(awk '{printf "%.0f", $1 * 1000}' /proc/uptime)"

if [ "$SKIP" = "high-noise" ]; then
    "$BIN" -m "$MODEL" -p "$(cat "$PROMPTFILE")" -ngl 33 -t 16 -c "$CTX" -b "$BATCH" -ub "$UB" \
        --diffusion-block-length "$BLOCK" --diffusion-steps "$STEPS" --diffusion-algorithm "$ALG" \
        --diffusion-step-skip high-noise --temp 0 --top-k 0 --top-p 1.0 --seed 1234 "$@" -n 1 >"$LOG" 2>&1 &
elif [ "$SKIP" = "low-noise" ]; then
    "$BIN" -m "$MODEL" -p "$(cat "$PROMPTFILE")" -ngl 33 -t 16 -c "$CTX" -b "$BATCH" -ub "$UB" \
        --diffusion-block-length "$BLOCK" --diffusion-steps "$STEPS" --diffusion-algorithm "$ALG" \
        --diffusion-step-skip low-noise --temp 0 --top-k 0 --top-p 1.0 --seed 1234 "$@" -n 1 >"$LOG" 2>&1 &
else
    "$BIN" -m "$MODEL" -p "$(cat "$PROMPTFILE")" -ngl 33 -t 16 -c "$CTX" -b "$BATCH" -ub "$UB" \
        --diffusion-block-length "$BLOCK" --diffusion-steps "$STEPS" --diffusion-algorithm "$ALG" \
        --temp 0 --top-k 0 --top-p 1.0 --seed 1234 "$@" -n 1 >"$LOG" 2>&1 &
fi
pid=$!

peak_swap_kb=0
peak_rss_kb=0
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
ngl=33
steps=$STEPS
ub=$UB
block=$BLOCK
algorithm=$ALG
skip=$SKIP
ctx=$CTX
batch=$BATCH
prompt_file=$PROMPTFILE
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
tail -n 20 "$LOG"
exit "$rc"
