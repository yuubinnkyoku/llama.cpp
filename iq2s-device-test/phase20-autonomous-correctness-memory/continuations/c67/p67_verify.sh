#!/system/bin/sh
# Phase 67 - verify the derived model: buffer placement, then hashes.
#
# Step 1 is the one that matters: with GGML_SCHED_DEBUG=2 the original model logs
#   done_getting_tensors: tensor 'blk.31.ffn_gate.weight' (iq1_m) ... using CPU instead
# If the Q4_0 conversion worked, that line must be gone and both nodes must sit on
# the HTP.
#
# Step 2 records the new 32-step hash baseline, three times per ngl, because the
# model changed so every hash moves.
#
#   sh p67_verify.sh <model-tag: orig|fix> <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

WHICH=${1:-fix}
TAG=${2:-v}

case "$WHICH" in
    orig) M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf ;;
    fix)  M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf ;;
    *) echo "P67 REFUSING unknown model $WHICH"; exit 2 ;;
esac
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2

echo "P67V model $WHICH $M"
[ -f "$M" ] || { echo "P67V_ABORT model missing $M"; exit 1; }

# --- step 1: buffer placement, scheduler debug on
echo "P67V --- placement check"
LOGD=$BASE/p67-sched-$WHICH.out
rm -f $LOGD
touch $BASE/.p67s-$WHICH
env WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
    WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 P53_NO_LOGITS=1 \
    sh $BASE/p53_run.sh 4 noreplay 44 "sched-$WHICH" 2 > $LOGD 2>&1
RC=$?
if [ "$RC" != "0" ]; then echo "P67V_ABORT placement run rc $RC"; exit 1; fi
R=$(p66_rundir $LOGD)
[ -n "$R" ] && [ -d "$R" ] || { echo "P67V_ABORT no run dir"; exit 1; }

CNT=$(grep -c "cannot be used with preferred buffer type" $R/stderr.txt 2>/dev/null)
echo "P67V_CPU_FALLBACK_LINES ${CNT:-0}"
if [ "${CNT:-0}" -gt 0 ]; then
    grep "cannot be used with preferred buffer type" $R/stderr.txt | sed 's/^/P67V_FALLBACK /' | head -4
fi
for W in blk.31.ffn_gate.weight blk.33.ffn_gate.weight; do
    B=$(grep -E "^node #.*ffn_gate-3[13] " $R/stderr.txt 2>/dev/null | head -1 | grep -oE '\[[A-Z0-9: ]+\]' | head -1)
    echo "P67V_NODE $W backend ${B:-unknown}"
done
echo "P67V_OUTPUT_NODE $(grep -E '^node #.*result_output ' $R/stderr.txt 2>/dev/null | head -1 | grep -oE '\[[A-Z0-9: ]+\]' | head -1)"
echo "P67V_SPLIT_COUNT $(grep -cE '^## SPLIT' $R/stderr.txt 2>/dev/null)"
echo "P67V_CPU_1NODE_SPLITS $(grep 'ggml-sched-split' $R/stderr.txt 2>/dev/null | awk '$3=="CPU" && $5==1' | wc -l)"

# --- step 2: new hash baseline, three runs per ngl
echo "P67V --- hash baseline"
p66_replay_set replay32.txt || exit 1
for NGL in 44 0; do
    for i in 1 2 3; do
        T="$TAG-$WHICH-n$NGL-$i"
        LOG=$BASE/p53-$T.out
        rm -f $LOG
        touch $BASE/.p67-$T
        C0=$(p66_cap); Z0=$(p66_tz)
        env WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
            WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 P53_PROMPT_TOKENS=0 P53_NO_LOGITS=0 \
            P53_MODEL="$M" \
            sh $BASE/p53_run.sh 32 replay $NGL "$T" 0 > $LOG 2>&1
        RC=$?
        C1=$(p66_cap); Z1=$(p66_tz)
        if [ "$RC" != "0" ]; then echo "P67V_ABORT hash run ngl $NGL i $i rc $RC"; exit 1; fi
        R=$(p66_rundir $LOG)
        [ -n "$R" ] && [ -d "$R" ] || { echo "P67V_ABORT no dir for $T"; exit 1; }
        H=$(sha256sum $R/logits.f32 2>/dev/null | cut -d' ' -f1)
        echo "P67V_HASH ngl $NGL i $i sha ${H:-NA} cap0 $C0-$C1 tz0 $Z0-$Z1"
    done
done

p66_replay_restore || exit 1
echo "P67V_DONE"
