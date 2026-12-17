#!/usr/bin/env bash
# Phase 89 goal 1 and 2: test-backend-ops on the device.
#   p89_tbo.sh <mode>   mode = test | perf | perf_all
# Wrap with: bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_tbo.sh test
#
# The perf shapes below are the ones test-backend-ops actually builds for every
# type (tests/test-backend-ops.cpp: "few src1 rows" loop), so q4_0 can be measured
# on the same shape. The params filter is a regex over the vars string.
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs/tbo
MODE=${1:-test}
mkdir -p "$OUT"

adb connect "$SERIAL" >/dev/null 2>&1
for _ in $(seq 1 20); do
    [ "$(adb devices | awk -v s="$SERIAL" '$1==s{print $2}')" = "device" ] && break
    sleep 2
done
SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
[ -n "${SER:-}" ] || { echo "P89T NO_DEVICE"; exit 3; }
export ANDROID_SERIAL="$SER"

for f in p89_cleanup.sh p89_info.sh; do
    adb push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
done
adb shell "chmod 755 $D/*.sh"

echo "=== cleanup before the runs ==="
adb shell "sh $D/p89_cleanup.sh" 2>&1 | tr -d '\r' | tail -5

echo "=== device says ==="
adb shell "sh $D/p89_info.sh" 2>&1 | tr -d '\r' | grep -E "P89I_MEM|P89I_DF_DATA|P89I_THERMAL|P89I_ORPHANS"

run_one() {  # $1 name, $2 test-backend-ops args
    local name=$1
    shift
    echo "=== TBO $name ==="
    adb shell "cd $D && LD_LIBRARY_PATH=$D ./test-backend-ops $* > $D/tbo_$name.txt 2>&1; echo EXIT=\$?" | tr -d '\r'
    adb pull "$D/tbo_$name.txt" "$(cygpath -w "$OUT/$name.txt")" >/dev/null 2>&1
    sed 's/\x1b\[[0-9;]*m//g' "$OUT/$name.txt" | grep -E "tests passed|backends passed|FAIL|error:" | head -20
    echo "P89T $name done"
}

case "$MODE" in
    test)
        run_one tq1_0 "test -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'"
        echo "=== summary ==="
        sed 's/\x1b\[[0-9;]*m//g' "$OUT/tq1_0.txt" | grep -cE "OK$|SUPPORTED" >/dev/null 2>&1
        sed 's/\x1b\[[0-9;]*m//g' "$OUT/tq1_0.txt" | grep -E "tests passed|FAIL|not supported|exceeds memory" | tail -15
        echo "=== first FAIL blocks ==="
        awk '/FAIL/{c++; print; for (i=0;i<14;i++) {getline; print}} c>=3{exit}' "$OUT/tq1_0.txt" | head -60
        ;;
    perf)
        # perf mode uses its own case list (tests/test-backend-ops.cpp: "for bs in {1,2,3,4,5,8,512}"), not the eval list
        for spec in "m=4096,n=1,k=14336" "m=4096,n=8,k=14336" "m=4096,n=512,k=14336"; do
            tag=$(echo "$spec" | tr ',' '_' | tr '=' '-')
            run_one "perf_tq1_0_$tag" "perf -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,type_b=f32,$spec,'"
            run_one "perf_q4_0_$tag"  "perf -o MUL_MAT -b HTP0 -p 'type_a=q4_0,type_b=f32,$spec,'"
            echo "--- us/run ---"
            for t in tq1_0 q4_0; do
                sed 's/\x1b\[[0-9;]*m//g' "$OUT/perf_${t}_$tag.txt" | grep -E "us/run" | sed "s/^/P89P $t /"
            done
        done
        ;;
    perf_all)
        run_one perf_tq1_0_all "perf -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'"
        ;;
    *)
        echo "P89T unknown mode $MODE"
        exit 2
        ;;
esac

echo "=== thermal/mem after ==="
adb shell "awk '/^MemAvailable:/{print \"mem_avail \"\$2}' /proc/meminfo; for z in /sys/class/thermal/thermal_zone*/temp; do printf '%s=%s ' \$(basename \$(dirname \$z)) \$(cat \$z); done; echo; ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep" | tr -d '\r'
echo "P89T_DONE $MODE"
