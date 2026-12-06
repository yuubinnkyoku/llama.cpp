#!/system/bin/sh
# Phase 80 evidence run: swap in one arm's lib set, run one 27B pass, restore
# the standard set and prove the restore.
#
#   sh p80_evid.sh <tag> <arm> <ngl> <prompt_tokens> <libdir> <replay|noreplay>
#
# The stock libs stay untouched between runs. MEM_MIN_KB is lowered to 4 GB
# because the NGL 44 placement skips the residency gate by design; the swap
# delta is recorded for every run and the speed A/B filters on it.
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs

TAG=${1:?tag required}
ARM=${2:?arm required}
NGL=${3:-44}
NT=${4:-128}
DIR=${5:?libdir required}
MODE=${6:-noreplay}
U=$L/$DIR

S_BASE=d950aa96
S_CPU=abecaf60
S_HEX=c9dadbde
S_SKEL=cdc628a9

cap() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
swapfree() { awk '/^SwapFree:/{print $2}' /proc/meminfo; }
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
want() {
    GOT=$(sha "$L/$1")
    [ "$GOT" = "$2" ] || { echo "P80E REFUSING $1 $GOT != $2"; return 2; }
    return 0
}
prefix_ok() { case "$2" in "$1"*) return 0 ;; *) return 1 ;; esac; }

# ---- standard set identity ------------------------------------------------
prefix_ok "$S_BASE" "$(sha $L/libggml-base.so)"    || { echo "P80E REFUSING stock base $(sha $L/libggml-base.so)"; exit 2; }
prefix_ok "$S_CPU"  "$(sha $L/libggml-cpu.so)"     || { echo "P80E REFUSING stock cpu $(sha $L/libggml-cpu.so)"; exit 2; }
prefix_ok "$S_HEX"  "$(sha $L/libggml-hexagon.so)" || { echo "P80E REFUSING stock hex $(sha $L/libggml-hexagon.so)"; exit 2; }
prefix_ok "$S_SKEL" "$(sha $L/libggml-htp-v81.so)" || { echo "P80E REFUSING stock skel $(sha $L/libggml-htp-v81.so)"; exit 2; }

STOCK_SHA=$(sha $L/libggml-htp-v81.so)
SNAP=$L/p80-snap-$TAG
rm -rf $SNAP; mkdir -p $SNAP || exit 2
for f in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so; do
    cp $L/$f $SNAP/$f || { echo "P80E REFUSING snapshot $f"; exit 2; }
done

# ---- candidate manifest ---------------------------------------------------
[ -f "$U/sha256.txt" ] || { echo "P80E REFUSING missing $U/sha256.txt"; exit 2; }
BAD=0
while read -r H F; do
    [ -n "${H:-}" ] || continue
    GOT=$(sha "$U/$F")
    [ "$GOT" = "$H" ] || { echo "P80E REFUSING manifest $F $GOT != $H"; BAD=1; }
done < "$U/sha256.txt"
[ $BAD -eq 0 ] || exit 2

C_BASE=$(awk '$2=="libggml-base.so"{print $1}' "$U/sha256.txt")
C_CPU=$(awk '$2=="libggml-cpu.so"{print $1}' "$U/sha256.txt")
C_HEX=$(awk '$2=="libggml-hexagon.so"{print $1}' "$U/sha256.txt")
C_SKEL=$(awk '$2=="libggml-htp-v81.so"{print $1}' "$U/sha256.txt")

put() {
    cp "$U/$1" "$L/$1" || return 2
    chmod 644 "$L/$1"
    want "$1" "$2" || return 2
    echo "P80E_LIB $1 $2"
}

RBASE=$(cat $L/replay.txt 2>/dev/null)
RSHA=$(sha $L/replay.txt)

echo "P80E start tag $TAG arm $ARM ngl $NGL nt $NT set $DIR mode $MODE uptime $(cut -d' ' -f1 /proc/uptime) cap0 $(cap) tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)"
echo "P80E mem_before $(memavail) swapfree $(swapfree) pswpout $(pswpout)"
echo "P80E replay_mode $MODE contents ${RBASE:-none} sha ${RSHA:-none}"

put libggml-base.so    "$C_BASE" || exit 2
put libggml-cpu.so     "$C_CPU"  || exit 2
put libggml-hexagon.so "$C_HEX"  || exit 2
put libggml-htp-v81.so "$C_SKEL" || exit 2

C0=$(cap); S0=$(date +%s); SW0=$(pswpout); M0=$(memavail)
env WANT_SKEL=$C_SKEL GUARD_PAGES=2097152 RUN_TIMEOUT=1800 MEM_MIN_KB=4000000 \
    WARM_SKIP_TOUCH=1 WARM_RES_MIN_PCT=0 \
    GGML_HEXAGON_VERBOSE=0 \
    P53_PROMPT_TOKENS=$NT P53_NO_LOGITS=1 \
    sh $BASE/p53_run.sh 4 $MODE $NGL $TAG 0 > $BASE/p80e-$TAG.out 2>&1
RC=$?
S1=$(date +%s); C1=$(cap); SW1=$(pswpout); M1=$(memavail)

R=$(grep -oE "P53_END .* dir [^ ]+" $BASE/p80e-$TAG.out 2>/dev/null | awk '{print $NF}')
[ -n "$R" ] || R=$(ls -td $BASE/runs/*/ 2>/dev/null | head -1)
[ -n "$R" ] || { echo "P80E FAIL no run dir"; RC=9; }
EXIT=$(cat $R/exit.txt 2>/dev/null)
PF=$(grep -oE "PREFILL seg 0 tokens [0-9]+ ms [0-9.]+" $BASE/p80e-$TAG.out | awk '{print $7}' | tail -1)
DEC=$(grep -oE "RESULT forwards [0-9]+ decode_ms [0-9.]+" $BASE/p80e-$TAG.out | awk '{print $5}' | tail -1)
TOK=$(grep -c "^TOKEN step" $R/stdout.txt 2>/dev/null)
SPLITS=$(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' $R/stderr.txt 2>/dev/null | tail -1)
CAPS=$(grep -oE 'P53_CAP_STABLE [A-Z]+.*' $BASE/p80e-$TAG.out 2>/dev/null | tail -1)
echo "P80E_RUN tag $TAG arm $ARM ngl $NGL nt $NT set $DIR mode $MODE rc $RC exit ${EXIT:-NA} wall_s $((S1 - S0)) prefill_ms ${PF:-NA} decode_ms ${DEC:-NA} tokens ${TOK:-0} swap_delta_pages $((SW1 - SW0)) mem0 $M0 mem1 $M1 cap0 $C0-$C1 tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) dir $R"
echo "P80E_SPLITS ${SPLITS:-NA}"
echo "P80E_CAPS ${CAPS:-NA}"
echo "P80E_OUT $(grep -E '^RESULT|^TOKEN step' $R/stdout.txt 2>/dev/null | head -8 | tr '\n' '|')"
echo "P80E_TOKENS_ALL $(grep -E '^TOKEN step' $R/stdout.txt 2>/dev/null | tr '\n' '|')"
echo "P80E_ERR $(tail -8 $R/stderr.txt 2>/dev/null | tr '\n' '|')"

if [ "$RC" != "0" ] || [ "${EXIT:-x}" != "0" ]; then
    for p in $(ps -A -o PID,NAME | awk '/decode-probe/{print $1}'); do
        echo "P80E KILL orphan $p"
        kill -9 $p 2>/dev/null
    done
    sleep 2
fi

# ---- restore and prove ----------------------------------------------------
for f in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v81.so; do
    cp $SNAP/$f $L/$f || exit 2
    chmod 644 $L/$f
done

prefix_ok "$S_BASE" "$(sha $L/libggml-base.so)"    || { echo "P80E RESTORE_FAIL base"; exit 2; }
prefix_ok "$S_CPU"  "$(sha $L/libggml-cpu.so)"     || { echo "P80E RESTORE_FAIL cpu"; exit 2; }
prefix_ok "$S_HEX"  "$(sha $L/libggml-hexagon.so)" || { echo "P80E RESTORE_FAIL hex"; exit 2; }
prefix_ok "$S_SKEL" "$(sha $L/libggml-htp-v81.so)" || { echo "P80E RESTORE_FAIL skel"; exit 2; }

echo "P80E_RESTORED skel $(sha $L/libggml-htp-v81.so) (was $STOCK_SHA) cpu $(sha $L/libggml-cpu.so) mem_after $(memavail) swapfree $(swapfree)"
echo "P80E_STRAY $(ps -A -o PID,NAME | awk '/decode-probe/{printf "%s ", $1}')"
echo "P80E_DONE tag $TAG rc $RC"
