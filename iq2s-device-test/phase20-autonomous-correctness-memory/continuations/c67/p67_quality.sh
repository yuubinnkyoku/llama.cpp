#!/system/bin/sh
# Phase 67 - quality and hash for the derived model.
#
# The two converted tensors changed, so every hash moves and the quality gate is
# mandatory. Order: 64-step once for the NLL/argmax comparison, then the 32-step
# baseline three times per ngl.
#
#   sh p67_quality.sh <orig|fix> <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

WHICH=${1:-fix}
TAG=${2:-q}
case "$WHICH" in
    orig) M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf ; MB=9259510912 ;;
    fix)  M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf ; MB=9320787072 ;;
    *) echo "P67Q REFUSING unknown model $WHICH"; exit 2 ;;
esac
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2

run() {  # $1 tag, $2 steps, $3 replay-mode, $4 ngl, $5 logits-on(1)/off(0)
    T=$1; ST=$2; RM=$3; NGL=$4
    LOG=$BASE/p53-$T.out
    rm -f $LOG
    touch $BASE/.p67q-$T
    C0=$(p66_cap); Z0=$(p66_tz)
    env MODEL_PATH="$M" WANT_MODEL_BYTES=$MB WANT_SKEL=$SKEL \
        GUARD_PAGES=2097152 RUN_TIMEOUT=3600 MEM_MIN_KB=4000000 \
        WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
        sh $BASE/p53_run.sh $ST $RM $NGL "$T" 0 > $BASE/p67q-stdout-$T.out 2>&1
    RC=$?
    C1=$(p66_cap); Z1=$(p66_tz)
    [ "$RC" = "0" ] || { echo "P67Q_ABORT $T rc $RC"; return 1; }
    [ -f $LOG ] || { echo "P67Q_ABORT $T no log"; return 1; }
    if [ $BASE/.p67q-$T -nt $LOG ]; then echo "P67Q_ABORT $T stale log"; return 1; fi
    R=$(p66_rundir $LOG)
    [ -n "$R" ] && [ -d "$R" ] || { echo "P67Q_ABORT $T no run dir ($(head -c 200 $LOG | tail -2))"; return 1; }
    EX=$(cat $R/exit.txt 2>/dev/null)
    H=$(sha256sum $R/logits.f32 2>/dev/null | cut -d' ' -f1)
    SW=$(grep -oE "delta_pages [0-9-]+" $LOG 2>/dev/null | tail -1 | sed 's/delta_pages //')
    echo "P67Q_RUN $T steps $ST mode $RM ngl $NGL exit ${EX:-NA} sha ${H:-NA} swap ${SW:-NA} cap0 $C0-$C1 tz0 $Z0-$Z1 dir $R"
    return 0
}

echo "P67Q model $WHICH $M bytes $MB cap0 $(p66_cap) tz0 $(p66_tz)"

# 64-step quality, replay64 tokens, NGL 44
p66_replay_set replay64.txt || exit 1
run "$TAG-$WHICH-64" 64 replay 44 || exit 1

# 32-step hash baseline, three runs per ngl
p66_replay_set replay32.txt || exit 1
for NGL in 44 0; do
    for i in 1 2 3; do
        run "$TAG-$WHICH-32-n$NGL-$i" 32 replay $NGL || exit 1
    done
done

p66_replay_restore || exit 1
echo "P67Q_DONE"
