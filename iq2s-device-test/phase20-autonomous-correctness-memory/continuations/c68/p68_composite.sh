#!/system/bin/sh
# Phase 68 goal 1-1 - the composite scenario: 512 token prefill, then 128 decode steps.
#
# This is the carried over item from Phases 65, 66 and 67. It is also the number
# that matters most for how the device actually feels, because real use is a long
# prompt followed by a long answer, not either one alone.
#
# Standard model, ngl 44, threads 6. Wall time is reported alongside the probe's
# own prefill_ms and decode_ms so the total is not double counted.
#
#   sh p68_composite.sh <tag> [runs]
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-c}
RUNS=${2:-3}
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
MODE=${MODE:-fixed}

echo "P68C start tag $TAG runs $RUNS prefill 512 decode 128 ngl 44 cap0 $(p66_cap) tz0 $(p66_tz)"
p66_model_check $MODEL 9259510912 16c9802111aa9ef3 || exit 1
p66_replay_set replay32.txt || exit 1

i=1
while [ $i -le $RUNS ]; do
    T="$TAG-$i"
    LOG=$BASE/p53-$T.out
    rm -f $LOG
    touch $BASE/.p68c-$T
    C0=$(p66_cap); Z0=$(p66_tz)
    MA0=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    S0=$(date +%s)
    env WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=3600 MEM_MIN_KB=4000000 \
        WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
        P53_STEPS_MAX=128 P53_PROMPT_TOKENS=512 P53_NO_LOGITS=1 \
        sh $BASE/p53_run.sh 128 noreplay 44 "$T" 0 > /dev/null 2>&1
    RC=$?
    S1=$(date +%s)
    C1=$(p66_cap); Z1=$(p66_tz)
    MA1=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    WALL=$((S1 - S0))
    if [ "$RC" != "0" ]; then echo "P68C_ABORT $T rc $RC wall ${WALL}s"; exit 1; fi
    [ -f $LOG ] || { echo "P68C_ABORT $T no log"; exit 1; }
    if [ $BASE/.p68c-$T -nt $LOG ]; then echo "P68C_ABORT $T stale log"; exit 1; fi
    R=$(p66_rundir $LOG) || { echo "P68C_ABORT $T no run dir"; exit 1; }
    [ -d "$R" ] || { echo "P68C_ABORT $T dir missing"; exit 1; }
    EX=$(cat $R/exit.txt 2>/dev/null)
    PF=$(grep -oE "PREFILL seg 0 tokens [0-9]+ ms [0-9.]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $7}')
    PFTOK=$(grep -oE "PREFILL seg 0 tokens [0-9]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $5}')
    DEC=$(grep -oE "RESULT forwards [0-9]+ decode_ms [0-9.]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $5}')
    FWD=$(grep -oE "RESULT forwards [0-9]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $3}')
    SW=$(grep -oE "pswpout [0-9]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $2}')
    echo "P68C_RUN $T exit ${EX:-NA} prefill_tok ${PFTOK:-NA} prefill_ms ${PF:-NA} forwards ${FWD:-NA} decode_ms ${DEC:-NA} wall_s $WALL cap0 $C0-$C1 tz0 $Z0-$Z1 mem $MA0-$MA1"
    i=$((i + 1))
done

p66_replay_restore || exit 1
echo "P68C_DONE cap $(p66_cap) tz $(p66_tz)"
