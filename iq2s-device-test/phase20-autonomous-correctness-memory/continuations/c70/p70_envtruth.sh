#!/system/bin/sh
# Phase 70 - is the env hang real, or does a killed llama-cli poison the next run?
#
# Phase 69 reported that each of the five switches is individually mandatory,
# because dropping any one hung. Reading the code makes that doubtful: FFN_OFFLOAD
# defaults to 1, which is exactly the value the env block passes, so dropping it
# cannot change behaviour. Yet it hung too.
#
# Every variant after the first hung, which points at the test order rather than
# the env: a llama-cli killed mid load may leave the HTP session wedged, so the
# next run hangs no matter what it was given.
#
# This runs full, no-FFNOFF, full in that order. If the middle one hangs and the
# last one loads, the poisoning story is right and the five-variable conclusion
# needs retracting.
#
#   sh p70_envtruth.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
. $BASE/p66_common.sh

TAG=${1:-t}
C=$BASE/cli68
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
TMO=90

FULL="GGML_HEXAGON_MM_SELECT=1 GGML_HEXAGON_IQ2S_GATHER=1 GGML_HEXAGON_IQ3XXS_GATHER=1 GGML_HEXAGON_IQ3S_GATHER=1 GGML_HEXAGON_FFN_OFFLOAD=1 GGML_HEXAGON_NHVX=8 GGML_HEXAGON_OPPOLL=0 GGML_HEXAGON_OPBATCH=1280 P20_EARLY_SOURCE_RELEASE=1 P44_NTHREADS=8"
NOFFN=$(echo $FULL | tr ' ' '\n' | grep -v FFN_OFFLOAD | tr '\n' ' ')

try() {
    LAB=$1; E=$2
    cat $MODEL > /dev/null 2>&1
    S=$(date +%s)
    env LD_LIBRARY_PATH=$C ADSP_LIBRARY_PATH=$C GGML_HEXAGON_DEVICES=HTP0:0 $E \
        timeout -k 5 -s TERM $TMO $C/llama-cli -m $MODEL -ngl 44 -c 256 -n 4 -t 6 --temp 0 \
        -p "hi" --no-warmup -st > /tmp/t.log 2>&1
    RC=$?
    case $RC in
        0) V="LOADS" ;;
        137|124) V="HANG" ;;
        *) V="RC$RC" ;;
    esac
    echo "P70T_RESULT $LAB $V rc $RC wall $(( $(date +%s) - S ))s"
    if [ "$RC" != "0" ]; then
        for p in $(ps -A -o PID,NAME | awk '/llama-cli/{print $1}'); do kill -9 $p 2>/dev/null; done
        sleep 10
    fi
    rm -f /tmp/t.log
}

echo "P70T start tag $TAG timeout ${TMO}s cap0 $(p66_cap)"
try "1-no-MMSELECT"   "$(echo $FULL | tr " " "\n" | grep -v MM_SELECT | tr "\n" " ")"
try "2-full"          "$FULL"
try "3-no-IQ3XXS"     "$(echo $FULL | tr " " "\n" | grep -v IQ3XXS_GATHER | tr "\n" " ")"
try "4-full"          "$FULL"
try "5-no-IQ3S"       "$(echo $FULL | tr " " "\n" | grep -v IQ3S_GATHER | tr "\n" " ")"
try "6-full"          "$FULL"
echo "P70T stray $(ps -A -o PID,NAME | awk '/llama-cli/{printf "%s ", $1}')"
echo "P70T_DONE"
