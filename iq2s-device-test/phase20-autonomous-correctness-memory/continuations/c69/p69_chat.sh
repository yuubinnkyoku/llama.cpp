#!/system/bin/sh
# Phase 69 goal 2-2 - chat template sanity through llama-cli.
#
# Not a benchmark: this is the check that the thing produces sensible answers in
# the shapes a user would actually use, Japanese and code. Two prompts, short
# answers, the full env block from the Phase 68 procedure.
#
#   sh p69_chat.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-chat}
C=$BASE/cli68
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
ENVBLK="GGML_HEXAGON_MM_SELECT=1 GGML_HEXAGON_IQ2S_GATHER=1 GGML_HEXAGON_IQ3XXS_GATHER=1 GGML_HEXAGON_IQ3S_GATHER=1 GGML_HEXAGON_FFN_OFFLOAD=1 GGML_HEXAGON_NHVX=8 GGML_HEXAGON_OPPOLL=0 GGML_HEXAGON_OPBATCH=1280 P20_EARLY_SOURCE_RELEASE=1 P44_NTHREADS=8"

p66_model_check $MODEL 9259510912 16c9802111aa9ef3 || exit 1
cat $MODEL > /dev/null 2>&1

ask() {  # $1 label, $2 prompt
    LAB=$1; P=$2
    OUT=$BASE/p69-$TAG-$LAB.log
    S=$(date +%s)
    env LD_LIBRARY_PATH=$C ADSP_LIBRARY_PATH=$C GGML_HEXAGON_DEVICES=HTP0:0 $ENVBLK \
        timeout -k 5 -s TERM 300 $C/llama-cli -m $MODEL -ngl 44 -c 512 -n 48 -t 6 --temp 0 \
        --no-warmup -st -p "$P" > $OUT 2>&1
    RC=$?
    W=$(( $(date +%s) - S ))
    echo "P69C_RESULT $LAB rc $RC wall ${W}s rate $(grep -oE 'Generation: [0-9.]+ t/s' $OUT | head -1)"
    echo "P69C_REPLY $LAB $(sed -n '/^> /,$p' $OUT | grep -v '^>' | grep -v '^\[' | grep -v '^$' | head -4 | tr '\n' ' ' | cut -c1-400)"
}

echo "P69C start tag $TAG cap0 $(p66_cap) tz0 $(p66_tz)"
ask ja   "計測の規律がなぜ重要なのか、短く説明してください。"
ask code "Write a short Python function that returns the mean of a list, with one edge case handled."
echo "P69C stray $(ps -A -o PID,NAME | awk '/llama-cli/{printf "%s ", $1}')"
