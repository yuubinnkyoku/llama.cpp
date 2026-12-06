#!/usr/bin/env bash
# Phase 80 speed A/B session. One gate hold: warm-up, then nine runs in
# round-robin order A B C A B C A B C, then the C replay check if the session
# had to fall back to noreplay.
#
#   bash /d/npu-gate/gate.sh with --project 27b -- bash p80_session.sh
#
# Arms:
#   A  plain upstream d80eed8d8, four libs rebuilt from that commit
#   B  hexagon-iq-tiled build, the four IQ types enabled
#   C  the fork standard four libs, copied off the device and verified
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c80}
OUT=${OUT:-$HERE/logs}
B=/data/local/tmp/c46-27b
L=$B/libs
NGL=${NGL:-44}
NT=${NT:-128}
EXPECTED="3404 3655 364 11"
mkdir -p "$OUT"

log() { echo "$@" ; echo "$@" >> "$OUT/p80_session.log"; }

adb connect "$ANDROID_SERIAL" >/dev/null 2>&1
adb wait-for-device
: > "$OUT/p80_session.log"

restore_replay() {
    if adb shell "[ -f $L/p80-replay-stock.txt ]" 2>/dev/null; then
        adb shell "cp $L/p80-replay-stock.txt $L/replay.txt"
        GOT=$(adb shell "sha256sum $L/replay.txt" 2>/dev/null | cut -d' ' -f1 | tr -d '\r')
        log "P80S REPLAY_RESTORED $GOT (want 430ca11e62ba3bb141f6570f3de73d87f2d10010fe9c48140d563cfe48e6b21a)"
    fi
}
trap restore_replay EXIT

echo "== Phase 80 session =="
log "P80S begin $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "P80S pre $(adb shell 'cut -d" " -f1 /proc/uptime; grep -E "^(MemAvailable|SwapFree):" /proc/meminfo; ps -A -o PID,NAME | grep -c decode-probe' | tr '\n' ' ')"

# ---- stop the resident apps ----------------------------------------------
tr -d '\r' < "$HERE/p80_cleanup.sh" > "$HERE/p80_cleanup_lf.sh"
adb push "$(cygpath -w "$HERE/p80_cleanup_lf.sh")" "$B/p80_cleanup.sh" >/dev/null || exit 2
adb shell "sh $B/p80_cleanup.sh" 2>&1 | tee -a "$OUT/p80_session.log"
log "P80S after_cleanup $(adb shell 'grep -E "^(MemAvailable|SwapFree):" /proc/meminfo' | tr '\n' ' ' | tr -d '\r')"

# ---- stage the three arms once -------------------------------------------
for arm in a b c; do
    case "$arm" in
        a) SRC=$REPO/libs/up80a ;;
        b) SRC=$REPO/libs/up80b ;;
        c) SRC=$REPO/libs/up80c ;;
    esac
    bash "$HERE/p80_push.sh" "$SRC" "up80$arm" | tee -a "$OUT/p80_session.log" || exit 2
done

tr -d '\r' < "$HERE/p80_evid.sh" > "$HERE/p80_evid_lf.sh"
adb push "$(cygpath -w "$HERE/p80_evid_lf.sh")" "$B/p80_evid.sh" >/dev/null || exit 2

# ---- replay file ----------------------------------------------------------
adb pull "$L/replay.txt" "$(cygpath -w "$OUT/replay_stock_host.txt")" >/dev/null 2>&1
adb shell "cp $L/replay.txt $L/p80-replay-stock.txt"
printf '%s\n' "$EXPECTED" > "$OUT/replay_expected.txt"
adb push "$(cygpath -w "$OUT/replay_expected.txt")" "$L/replay.txt" >/dev/null || exit 2
log "P80S REPLAY_SET $(adb shell 'cat /data/local/tmp/c46-27b/libs/replay.txt; sha256sum /data/local/tmp/c46-27b/libs/replay.txt' | tr '\n' ' ' | tr -d '\r')"

wait_mem() {
    for i in $(seq 1 24); do
        read -r MA SF <<< "$(adb shell 'awk "/^MemAvailable:/{a=\$2} /^SwapFree:/{s=\$2} END{print a, s}" /proc/meminfo' | tr -d '\r')"
        if [ "${MA:-0}" -ge 5000000 ] && [ "${SF:-0}" -ge 4000000 ]; then
            return 0
        fi
        sleep 5
    done
    log "P80S MEM_LOW mem_avail ${MA:-NA} swap_free ${SF:-NA}"
    return 0
}

run_one() {
    tag=$1; arm=$2; set=$3; mode=$4
    wait_mem
    log "P80S START tag $tag arm $arm set $set mode $mode $(date -u +%H:%M:%S)"
    adb shell "sh $B/p80_evid.sh $tag $arm $NGL $NT $set $mode" > "$OUT/p80_$tag.evid" 2>&1
    rc=$?
    cat "$OUT/p80_$tag.evid" | tee -a "$OUT/p80_session.log"
    log "P80S END tag $tag rc $rc"
    return 0
}

# ---- warm-up --------------------------------------------------------------
run_one w0 A up80a replay
W0RC=$(grep -c 'P80E_RUN .* rc 0 exit 0' "$OUT/p80_w0.evid" 2>/dev/null)
W0TOK=$(grep -m1 '^P80E_OUT' "$OUT/p80_w0.evid" 2>/dev/null | grep -oE 'TOKEN step [0-9]+ id [0-9]+' | awk '{print $5}' | tr '\n' ' ' | sed 's/ $//')
MODE=noreplay
if [ "${W0RC:-0}" -ge 1 ] && [ "$W0TOK" = "$EXPECTED" ]; then
    MODE=replay
fi
log "P80S WARMUP rc ${W0RC:-0} tokens '${W0TOK:-}' expected '$EXPECTED' -> mode $MODE"

# ---- nine measured runs ---------------------------------------------------
for round in 1 2 3; do
    run_one a$round A up80a $MODE
    run_one b$round B up80b $MODE
    run_one c$round C up80c $MODE
done

# ---- C replay check when the session ran noreplay ------------------------
if [ "$MODE" = "noreplay" ]; then
    run_one creplay C up80c replay
fi

restore_replay
trap - EXIT
log "P80S post $(adb shell 'cut -d" " -f1 /proc/uptime; grep -E "^(MemAvailable|SwapFree):" /proc/meminfo; ps -A -o PID,NAME | grep -c decode-probe' | tr '\n' ' ')"
log "P80S done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo P80_SESSION_DONE
