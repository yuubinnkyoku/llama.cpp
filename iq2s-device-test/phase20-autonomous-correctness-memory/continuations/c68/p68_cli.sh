#!/system/bin/sh
# Phase 68 goal 1-2 - a short llama-cli run with the practical preset.
#
# Not a measurement in the strict sense, but the thing a user actually does: load
# the model, give it a prompt, watch the first token appear. Records time to first
# token and the generation rate, and stays well inside the five minute cap.
#
#   sh p68_cli.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-cli}
CLI=$BASE/cli63
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
OUT=$BASE/p68-$TAG.log

[ -x $CLI/llama-cli ] || { echo "P68L_ABORT no llama-cli at $CLI"; exit 1; }
[ -f "$MODEL" ] || { echo "P68L_ABORT model missing"; exit 1; }

echo "P68L start tag $TAG cap0 $(p66_cap) tz0 $(p66_tz) mem $(awk '/^MemAvailable/{print $2}' /proc/meminfo)"
echo "P68L cli $(sha256sum $CLI/llama-cli | cut -d' ' -f1) ver $($CLI/llama-cli --version 2>/dev/null | head -1)"

# llama-cli reloads the whole model, and with a cold page cache that alone
# exceeded the timeout. Preload it first, which is the same preload rule the
# measurement scripts follow.
cat $MODEL > /dev/null
C0=$(p66_cap); Z0=$(p66_tz); S0=$(date +%s)
env LD_LIBRARY_PATH=$CLI ADSP_LIBRARY_PATH=$CLI \
    GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 GGML_HEXAGON_OPPOLL=0 \
    GGML_CPU_TILED_MM_COUNT=1 \
    timeout -k 5 -s TERM 900 \
    $CLI/llama-cli -m $MODEL -ngl 44 -c 1024 -n 32 -t 6 --temp 0 \
        -p "Explain in one short paragraph why measurement discipline matters in systems work." \
        --no-warmup -st > $OUT 2>&1
RC=$?
S1=$(date +%s); C1=$(p66_cap); Z1=$(p66_tz)
WALL=$((S1 - S0))

echo "P68L rc $RC wall_s $WALL cap0 $C0-$C1 tz0 $Z0-$Z1"
echo "P68L rate $(grep -oE 'Prompt: [0-9.]+ t/s|Generation: [0-9.]+ t/s' $OUT | tr '\n' ' ')"
echo "P68L ttft $(grep -oE 'TTFT_MS [0-9.]+|\[ Prompt: [0-9.]+ t/s' $OUT | head -1)"
echo "P68L tiled $(grep -h 'ggml-tiled:' $OUT 2>/dev/null | tail -1)"
echo "P68L load $(grep -ciE 'error|failed' $OUT) error_lines"
tail -6 $OUT | sed 's/^/P68L_TAIL /'
echo "P68L mem_after $(awk '/^MemAvailable/{print $2}' /proc/meminfo) swapfree $(awk '/^SwapFree/{print $2}' /proc/meminfo)"
echo "P68L stray $(ps -A -o PID,NAME | awk '/llama-cli/{printf "%s ", $1}')"
