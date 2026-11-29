#!/system/bin/sh
# Phase 68 goal 0 - gates.
#
# In order: model presence for both models, unit stage, then the 32-step hashes.
# The model check comes first because Phase 66 lost forty minutes to a model that
# the owner had deleted on purpose; the rule is now to prove presence and, when
# absent, to suspect a deliberate removal before hunting for a copy.
#
#   sh p68_gate.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-g}
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2
MODELS=/data/local/tmp/llama.cpp/models

echo "P68G start tag $TAG uptime $(cut -d' ' -f1 /proc/uptime) cap0 $(p66_cap) tz0 $(p66_tz)"
echo "P68G mem $(awk '/^MemAvailable/{print $2}' /proc/meminfo) swapfree $(awk '/^SwapFree/{print $2}' /proc/meminfo)"

# --- 1. models
p66_model_check $MODELS/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf 9259510912 16c9802111aa9ef3
echo "P68G model_std rc=$?"
p66_model_check $MODELS/Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf 9320787072 36adf01d833aa4b3
echo "P68G model_fix rc=$?"

# --- 2. unit stage
sh $BASE/p62_run.sh unit "$TAG-u" 2>&1 | grep P62_UNIT

# --- 3. hashes
p66_replay_set replay32.txt || exit 1
for NGL in 44 0; do
    T="$TAG-n$NGL"
    LOG=$BASE/p53-$T.out
    rm -f $LOG
    touch $BASE/.p68-$T
    C0=$(p66_cap); Z0=$(p66_tz)
    env WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
        WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
        sh $BASE/p53_run.sh 32 replay $NGL "$T" 0 > $BASE/p68-stdout-$T.out 2>&1
    RC=$?
    C1=$(p66_cap); Z1=$(p66_tz)
    if [ "$RC" != "0" ]; then echo "P68G_ABORT ngl $NGL rc $RC"; continue; fi
    if [ ! -f $LOG ]; then echo "P68G_ABORT ngl $NGL no log"; continue; fi
    if [ $BASE/.p68-$T -nt $LOG ]; then echo "P68G_ABORT ngl $NGL stale log"; continue; fi
    R=$(p66_rundir $LOG) || { echo "P68G_ABORT ngl $NGL no run dir"; continue; }
    EX=$(cat $R/exit.txt 2>/dev/null)
    H=$(sha256sum $R/logits.f32 2>/dev/null | cut -d' ' -f1)
    echo "P68G_HASH ngl $NGL exit ${EX:-NA} sha ${H:-NA} cap0 $C0-$C1 tz0 $Z0-$Z1"
done

p66_replay_restore || exit 1
echo "P68G_DONE cap $(p66_cap) tz $(p66_tz)"
