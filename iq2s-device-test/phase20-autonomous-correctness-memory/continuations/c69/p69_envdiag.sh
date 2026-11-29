#!/system/bin/sh
# Phase 69 goal 3 - which env variables does llama-cli actually need?
#
# Phase 68 found that llama-cli hangs loading with ngl 44 when the probe's env
# block is missing, and that the full block fixes it. Dropping one variable at a
# time says which of them are load-bearing and which are tuning.
#
# 90 s per attempt: a healthy load plus a four token answer took 55 s in Phase 68,
# so 90 s separates "loads" from "hangs". Anything not rc 0 is treated as a hang
# and any leftover process is killed, since a wedged llama-cli holds the HTP.
#
#   sh p69_envdiag.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-env}
C=$BASE/cli68
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
TIMEOUT_S=${TIMEOUT_S:-90}

p66_model_check $MODEL 9259510912 16c9802111aa9ef3 || exit 1
[ -x $C/llama-cli ] || { echo "P69E_ABORT no cli68"; exit 1; }

# the full block, as one string of NAME=VALUE words
FULL="GGML_HEXAGON_MM_SELECT=1 GGML_HEXAGON_IQ2S_GATHER=1 GGML_HEXAGON_IQ3XXS_GATHER=1 GGML_HEXAGON_IQ3S_GATHER=1 GGML_HEXAGON_FFN_OFFLOAD=1 GGML_HEXAGON_NHVX=8 GGML_HEXAGON_OPPOLL=0 GGML_HEXAGON_OPBATCH=1280 P20_EARLY_SOURCE_RELEASE=1 P44_NTHREADS=8"

try() {  # $1 label, $2 env string
    LAB=$1; E=$2
    cat $MODEL > /dev/null 2>&1
    before=$(ps -A -o PID,NAME | awk '/llama-cli/{print $1}' | tr '\n' ' ')
    S=$(date +%s)
    env LD_LIBRARY_PATH=$C ADSP_LIBRARY_PATH=$C GGML_HEXAGON_DEVICES=HTP0:0 $E \
        timeout -k 5 -s TERM $TIMEOUT_S $C/llama-cli -m $MODEL -ngl 44 -c 256 -n 4 -t 6 --temp 0 \
        -p "hi" --no-warmup -st > /tmp/env.log 2>&1
    RC=$?
    W=$(( $(date +%s) - S ))
    RATE=$(grep -oE "Prompt: [0-9.]+ t/s" /tmp/env.log | head -1)
    case $RC in
        0)   V="LOADS" ;;
        137|124) V="HANG" ;;
        *)   V="RC$RC" ;;
    esac
    echo "P69E_RESULT $LAB $V rc $RC wall ${W}s ${RATE:-no-rate}"
    if [ "$RC" != "0" ]; then
        for p in $(ps -A -o PID,NAME | awk '/llama-cli/{print $1}'); do
            kill -9 $p 2>/dev/null
        done
        sleep 2
    fi
    rm -f /tmp/env.log
}

echo "P69E start tag $TAG timeout ${TIMEOUT_S}s cap0 $(p66_cap) tz0 $(p66_tz)"

try "all"        "$FULL"
try "no-MMSELECT"  "$(echo $FULL | tr ' ' '\n' | grep -v MM_SELECT   | tr '\n' ' ')"
try "no-IQ2SGATHER" "$(echo $FULL | tr ' ' '\n' | grep -v IQ2S_GATHER | tr '\n' ' ')"
try "no-IQ3XXS"     "$(echo $FULL | tr ' ' '\n' | grep -v IQ3XXS_GATHER | tr '\n' ' ')"
try "no-IQ3S"       "$(echo $FULL | tr ' ' '\n' | grep -v IQ3S_GATHER | tr '\n' ' ')"
try "no-FFNOFF"     "$(echo $FULL | tr ' ' '\n' | grep -v FFN_OFFLOAD | tr '\n' ' ')"

echo "P69E stray $(ps -A -o PID,NAME | awk '/llama-cli/{printf "%s ", $1}')"
