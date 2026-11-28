#!/system/bin/sh
# Phase 67 - does the Q4_0 conversion get those two tensors onto the HTP?
#
# p53_run.sh sends the inner runner's output to $BASE/p53-<tag>.out, and that is
# where SPLIT_RUN lives. Reading a caller-side capture file finds nothing, which
# cost one wasted run already; this version reads p53's own log and proves it is
# fresh against a marker before trusting it.
#
#   sh p67_place.sh <orig|fix> <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

WHICH=${1:-fix}
TAG=${2:-place}
case "$WHICH" in
    orig) M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf ; MB=9259510912 ;;
    fix)  M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf ; MB=9320787072 ;;
    *) echo "P67P REFUSING unknown model $WHICH"; exit 2 ;;
esac
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2
[ -f "$M" ] || { echo "P67P_ABORT model missing $M"; exit 1; }

T="$TAG-$WHICH"
LOG=$BASE/p53-$T.out
rm -f $LOG
touch $BASE/.p67p-$T
C0=$(p66_cap)
env MODEL_PATH="$M" WANT_MODEL_BYTES=$MB WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
    WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 P53_NO_LOGITS=1 \
    sh $BASE/p53_run.sh 4 noreplay 44 "$T" 2 > $BASE/p67-stdout-$T.out 2>&1
RC=$?
C1=$(p66_cap)
echo "P67P model $WHICH tag $T rc $RC cap0 $C0-$C1"
[ "$RC" = "0" ] || { echo "P67P_ABORT run failed rc $RC"; exit 1; }
[ -f $LOG ] || { echo "P67P_ABORT no p53 log at $LOG"; exit 1; }
if [ $BASE/.p67p-$T -nt $LOG ]; then echo "P67P_ABORT stale p53 log"; exit 1; fi

R=$(p66_rundir $LOG)
[ -n "$R" ] && [ -d "$R" ] || { echo "P67P_ABORT no run dir in $LOG"; exit 1; }
S=$R/stderr.txt
echo "P67P_rundir $R"

CNT=$(grep -c "cannot be used with preferred buffer type" $S 2>/dev/null)
echo "P67P_FALLBACK_LINES ${CNT:-0}"
grep "cannot be used with preferred buffer type" $S 2>/dev/null | head -3 | sed 's/^/P67P_FALLBACK /'

for LAYER in 31 33; do
    LINE=$(grep -E "^node #.*ffn_gate-$LAYER " $S 2>/dev/null | head -1)
    BE=$(echo "$LINE" | grep -oE '\[[A-Z0-9: ]+\]' | head -1)
    echo "P67P_NODE ffn_gate-$LAYER backend ${BE:-NOTFOUND}"
done
OUT=$(grep -E '^node #.*result_output ' $S 2>/dev/null | head -1 | grep -oE '\[[A-Z0-9: ]+\]' | head -1)
echo "P67P_NODE result_output backend ${OUT:-NOTFOUND}"
echo "P67P_SPLIT_HEADERS $(grep -cE '^## SPLIT' $S 2>/dev/null)"
echo "P67P_CPU_PARTS $(grep 'ggml-sched-split' $S 2>/dev/null | awk '$3=="CPU"' | wc -l)"
echo "P67P_CPU_1NODE $(grep 'ggml-sched-split' $S 2>/dev/null | awk '$3=="CPU" && $5==1' | wc -l)"
