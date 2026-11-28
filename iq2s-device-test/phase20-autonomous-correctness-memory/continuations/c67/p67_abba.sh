#!/system/bin/sh
# Phase 67 - decode, derived model against the original, twelve runs each.
#
# Only the model file differs; the binaries are the same on both arms, which is
# the point of this comparison. The derived model carries Q4_0 for two tensors
# that used to fall back to the CPU, so the question is whether removing those
# two CPU to HTP round trips shows up in decode time.
#
# Rules from p66_common.sh: run dir from SPLIT_RUN with rc 0 only, cap around
# every run, repeats flagged, replay restored and compared, abort on failure.
# Decode uses P53_PROMPT_TOKENS=128, since four forwards alone spreads 54%.
#
#   sh p67_abba.sh <tag> [runs per arm]
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-a}
RUNS=${2:-12}
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2

arm() {  # $1 = orig|fix
    case "$1" in
        orig) M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf ; MB=9259510912 ;;
        fix)  M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf ; MB=9320787072 ;;
        *) return 2 ;;
    esac
}

one() {  # $1 arm, $2 index
    A=$1; IDX=$2
    arm $A || return 2
    T="$TAG-$A-$IDX"
    LOG=$BASE/p53-$T.out
    rm -f $LOG
    touch $BASE/.p67a-$T
    C0=$(p66_cap); Z0=$(p66_tz)
    MA0=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    env MODEL_PATH="$M" WANT_MODEL_BYTES=$MB WANT_SKEL=$SKEL \
        GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
        WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
        P53_PROMPT_TOKENS=128 P53_NO_LOGITS=1 \
        sh $BASE/p53_run.sh 4 noreplay 44 "$T" 0 > /dev/null 2>&1
    RC=$?
    C1=$(p66_cap); Z1=$(p66_tz)
    MA1=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    if [ "$RC" != "0" ]; then echo "P67A_ABORT $T rc $RC"; return 1; fi
    [ -f $LOG ] || { echo "P67A_ABORT $T no log"; return 1; }
    if [ $BASE/.p67a-$T -nt $LOG ]; then echo "P67A_ABORT $T stale log"; return 1; fi
    R=$(p66_rundir $LOG) || { echo "P67A_ABORT $T no run dir"; return 1; }
    [ -n "$R" ] && [ -d "$R" ] || { echo "P67A_ABORT $T bad dir"; return 1; }
    DEC=$(grep -oE "RESULT forwards [0-9]+ decode_ms [0-9.]+" $R/stdout.txt 2>/dev/null | head -1 | awk '{print $5}')
    [ -n "$DEC" ] || { echo "P67A_ABORT $T no decode_ms"; return 1; }
    D=""
    p66_dup "$DEC" >/dev/null && D=" DUP!"
    echo "P67A_RUN $A idx $IDX decode_ms $DEC cap0 $C0-$C1 tz0 $Z0-$Z1 mem $MA0-$MA1$D"
    return 0
}

echo "P67A start tag $TAG runs $RUNS cap0 $(p66_cap) tz0 $(p66_tz)"
p66_replay_set replay32.txt || exit 2

i=1
while [ $i -le $RUNS ]; do
    if [ $((i % 2)) -eq 1 ]; then ORDER="orig fix"; else ORDER="fix orig"; fi
    for A in $ORDER; do one $A $i || exit 1; done
    i=$((i + 1))
done

p66_replay_restore || exit 1
echo "P67A_DONE cap $(p66_cap) tz $(p66_tz)"
