#!/usr/bin/env bash
# Phase 89 night window. Thermal re-measure at ngl 44, the ngl 65 attempt, and
# the r=3 reproduction under the same idle conditions.
#   p89_night.sh <mode>   mode = probe | a | c | b
# Wrap with: bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_night.sh <mode>
#
# Every adb call is pinned to one serial: the phone shows up on USB and on the
# wireless debugging port at the same time, which makes bare `adb` fail.
# No force-stop: the owner allows killing background processes only.
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs/night
MODE=${1:-probe}
COOL_TZ0=${COOL_TZ0:-52000}
COOL_WAIT_MAX=${COOL_WAIT_MAX:-900}
COOL_CAP_MIN=${COOL_CAP_MIN:-3000000}
mkdir -p "$OUT"

SER=${ANDROID_SERIAL:-$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')}
if [ -z "${SER:-}" ]; then
    # only touch the wireless route when nothing is attached (a second transport
    # makes the bare `adb` calls inside gate.sh ambiguous)
    adb connect 100.108.106.81:5555 >/dev/null 2>&1
    SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
fi
[ -n "${SER:-}" ] || { echo "P89N NO_DEVICE"; exit 3; }
A() { adb -s "$SER" "$@"; }
echo "P89N serial $SER"

for f in p89_cleanup.sh p89_bench1.sh p89_load.sh p89_evid.sh p89_info.sh p89_night_info.sh; do
    A push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
    A shell "chmod 755 $D/$f"
done

run_bench() {  # $1 tag, $2 reps, $3 ngl
    cool
    echo "=== bench $1 r=$2 ngl=$3 ==="
    A shell "sh $D/p89_bench1.sh $1 $2 $3" 2>&1 | tr -d '\r' | tee "$OUT/$1.log"
    A pull "$D/run-$1" "$(cygpath -w "$OUT/$1")" >/dev/null 2>&1
}

# the governor cap and the SoC temperature decide the result, so wait for both
cool() {
    local t0 tz0 cap
    t0=$(date +%s)
    while :; do
        tz0=$(A shell "cat /sys/class/thermal/thermal_zone0/temp" 2>/dev/null | tr -d '\r')
        cap=$(A shell "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq" 2>/dev/null | tr -d '\r')
        [ -n "${tz0:-}" ] || tz0=0
        [ -n "${cap:-}" ] || cap=0
        echo "P89N cool tz0=$tz0 cap_khz=$cap target=$COOL_TZ0 cap_min=$COOL_CAP_MIN elapsed=$(( $(date +%s) - t0 ))s"
        [ "$tz0" -le "$COOL_TZ0" ] && [ "$cap" -ge "$COOL_CAP_MIN" ] && break
        [ "$(( $(date +%s) - t0 ))" -ge "$COOL_WAIT_MAX" ] && { echo "P89N cool timeout"; break; }
        sleep 20
    done
}

echo "=== state before ==="
A shell "sh $D/p89_night_info.sh" 2>&1 | tr -d '\r' | tee "$OUT/state-before-$MODE.log"

if [ "$MODE" != "probe" ]; then
    echo "=== free background memory (kill-all only, never force-stop) ==="
    A shell "sh $D/p89_cleanup.sh" 2>&1 | tr -d '\r' | tee "$OUT/cleanup-$MODE.log"
fi

case "$MODE" in
    probe)
        ;;
    a)
        for tag in a6 a7 a8; do run_bench "$tag" 1 44; done
        ;;
    c)
        for tag in c1 c2; do run_bench "$tag" 1 65; done
        ;;
    ab)
        # same conditions back to back: ngl 44 then ngl 65, with the CPU cap
        # recorded, so the pair is comparable even when the SoC is throttled
        run_bench a6 1 44
        run_bench c1 1 65
        ;;
    ab2)
        # alternate the two settings to cancel the thermal drift
        run_bench a7 1 44
        run_bench c2 1 65
        run_bench a8 1 44
        run_bench c3 1 65
        ;;
    c3)
        run_bench c3 1 65
        ;;
    one)
        # generic: TAG=..., NGL=..., REP=...
        run_bench "${TAG:?tag required}" "${REP:-1}" "${NGL:-65}"
        ;;
    b)
        run_bench b2 3 44
        ;;
    *)
        echo "P89N unknown mode $MODE"; exit 2;;
esac

echo "=== state after ==="
A shell "sh $D/p89_night_info.sh" 2>&1 | tr -d '\r' | tee "$OUT/state-after-$MODE.log"
echo "P89N_DONE $MODE"
