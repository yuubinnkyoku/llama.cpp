#!/usr/bin/env bash
# Phase 89: short follow up runs. Pushes the current device scripts, then runs
# the 1 token load/repack probe and the profile evidence run with -v so the
# INFO/DEBUG lines of the backend are not dropped by the log level.
# Wrap with: bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_short.sh
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs/short
NGL=${NGL:-44}
mkdir -p "$OUT"

adb connect "$SERIAL" >/dev/null 2>&1
SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
[ -n "${SER:-}" ] || { echo "P89S NO_DEVICE"; exit 3; }
export ANDROID_SERIAL="$SER"

for f in p89_cleanup.sh p89_bench1.sh p89_load.sh p89_evid.sh p89_info.sh; do
    adb push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
    adb shell "chmod 755 $D/$f"
done

echo "=== state ==="
adb shell "sh $D/p89_cleanup.sh" 2>&1 | tr -d '\r' | grep -E "P89C before|P89C after|P89C focus"

echo "=== load / repack (1 token, -v) ==="
adb shell "sh $D/p89_load.sh L2 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/L2.log"
adb pull "$D/load-L2" "$(cygpath -w "$OUT/L2")" >/dev/null 2>&1

echo "=== evidence (profile, -v) ==="
adb shell "sh $D/p89_evid.sh e2 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/e2.log"
adb pull "$D/evid-e2" "$(cygpath -w "$OUT/e2")" >/dev/null 2>&1

echo "=== thermal / mem after ==="
adb shell "grep ^MemAvailable /proc/meminfo; for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' \"\$z\" \"\$(cat /sys/class/thermal/thermal_zone\$z/temp 2>/dev/null)\"; done; echo; ps -A -o PID,NAME | grep -iE 'llama|test-backend' | grep -v grep" | tr -d '\r'
echo "P89S_DONE"

echo "=== two more bench passes with thermal sampling ==="
for tag in ${EXTRA_TAGS:-a4 a5}; do
    adb shell "sh $D/p89_bench1.sh $tag 1 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/run-$tag" "$(cygpath -w "$OUT/$tag")" >/dev/null 2>&1
done
echo "P89S_EXTRA_DONE"
