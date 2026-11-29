#!/system/bin/sh
# Phase 69 goal 1 - per-op CPU time during decode.
#
# The counters are process-global and include prefill, so one run cannot separate
# the two. Two runs with the same 128 token prefix do: 8 decode steps and 1 decode
# step, then (A - B) / 7 is the per step decode breakdown. Prefill cancels because
# both runs load the same prefix.
#
# The instrumented cpu is installed for the duration and the standard one is put
# back afterwards, with the 32-step hash as proof that the standfit is restored.
#
#   sh p69_optime.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
. $BASE/p66_common.sh

TAG=${1:-op}
SKEL=cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
STD_CPU=abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51
OP_CPU=9ff80ee0d3f22e22f79c2d644a5f11eadc1ca1166403d687f925c2410bed546b

[ -f $L/libggml-cpu.so.c69op ] || { echo "P69O_ABORT instrument not installed"; exit 1; }
p66_model_check $MODEL 9259510912 16c9802111aa9ef3 || exit 1

run() {  # $1 tag, $2 steps
    T=$1; ST=$2
    LOG=$BASE/p53-$T.out
    rm -f $LOG
    touch $BASE/.p69-$T
    C0=$(p66_cap)
    env WANT_SKEL=$SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
        WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
        P53_PROMPT_TOKENS=128 P53_NO_LOGITS=1 GGML_CPU_OP_TIMING=1 \
        sh $BASE/p53_run.sh $ST noreplay 44 "$T" 0 > $BASE/p69-stdout-$T.out 2>&1
    RC=$?
    C1=$(p66_cap)
    if [ "$RC" != "0" ]; then echo "P69O_ABORT $T rc $RC"; return 1; fi
    [ -f $LOG ] || { echo "P69O_ABORT $T no log"; return 1; }
    if [ $BASE/.p69-$T -nt $LOG ]; then echo "P69O_ABORT $T stale"; return 1; fi
    R=$(p66_rundir $LOG) || { echo "P69O_ABORT $T no dir"; return 1; }
    N=$(grep -c "ggml-op-timing:" $R/stderr.txt 2>/dev/null)
    echo "P69O_RUN $T steps $ST dir $R op_lines ${N:-0} cap0 $C0-$C1"
    [ "${N:-0}" -gt 0 ] || { echo "P69O_ABORT $T no op timing output"; return 1; }
    return 0
}

echo "P69O start tag $TAG cap0 $(p66_cap) tz0 $(p66_tz)"
echo "P69O cpu_before $(sha256sum $L/libggml-cpu.so | cut -d' ' -f1)"

cp $L/libggml-cpu.so.c69op $L/libggml-cpu.so || exit 1
chmod 644 $L/libggml-cpu.so
GOT=$(sha256sum $L/libggml-cpu.so | cut -d' ' -f1)
[ "$GOT" = "$OP_CPU" ] || { echo "P69O_ABORT instrument sha $GOT"; exit 1; }
echo "P69O instrument_installed $GOT"

p66_replay_set replay32.txt || exit 1
run "$TAG-s8" 8  || { echo "P69O_RESTORING"; cp $L/libggml-cpu.so.c63prev2 $L/libggml-cpu.so 2>/dev/null; exit 1; }
A_DIR=$(p66_rundir $BASE/p53-$TAG-s8.out)
run "$TAG-s1" 1  || { echo "P69O_RESTORING"; cp $L/libggml-cpu.so.c63prev2 $L/libggml-cpu.so 2>/dev/null; exit 1; }
B_DIR=$(p66_rundir $BASE/p53-$TAG-s1.out)

echo "P69O_A_DIR $A_DIR"
echo "P69O_B_DIR $B_DIR"
echo "--- A (8 steps, prefill + 8 decode)"
grep "ggml-op-timing:" $A_DIR/stderr.txt | sed 's/^/P69O_A /'
echo "--- B (1 step, prefill + 1 decode)"
grep "ggml-op-timing:" $B_DIR/stderr.txt | sed 's/^/P69O_B /'

# restore the standard cpu and prove it
cp $L/libggml-cpu.so.c64dot $L/libggml-cpu.so || cp $L/libggml-cpu.so.c63prev2 $L/libggml-cpu.so
chmod 644 $L/libggml-cpu.so
GOT2=$(sha256sum $L/libggml-cpu.so | cut -d' ' -f1)
if [ "$GOT2" = "$STD_CPU" ]; then echo "P69O standard_restored $GOT2"; else echo "P69O RESTORE_MISMATCH $GOT2"; fi
p66_replay_restore || exit 1
echo "P69O_DONE"
