#!/usr/bin/env bash
# Phase 89 night window: is the device idle enough to start a fair run?
# READY when the screen is not awake and MemAvailable is large enough.
#   NEED_KB (default 8800000) and POLL (default 300) are read from the env.
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
NEED_KB=${NEED_KB:-3500000}
D=/data/local/tmp/c89

adb connect 100.108.106.81:5555 >/dev/null 2>&1
SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
[ -n "${SER:-}" ] || { echo "P89W NO_DEVICE"; exit 3; }
export ANDROID_SERIAL="$SER"

MA=$(adb shell "awk '/^MemAvailable:/{print \$2}' /proc/meminfo" 2>/dev/null | tr -d '\r')
SC=$(adb shell "dumpsys power 2>/dev/null | sed -n 's/.*mWakefulness=\([A-Za-z]*\).*/\1/p' | head -1" 2>/dev/null | tr -d '\r')
FG=$(adb shell "dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1" 2>/dev/null | tr -d '\r')
TZ=$(adb shell "for i in \$(seq 0 54); do cat /sys/class/thermal/thermal_zone\$i/temp 2>/dev/null; done | sort -n | tail -1" 2>/dev/null | tr -d '\r')
[ -n "${MA:-}" ] || { echo "P89W NO_DEVICE"; exit 3; }

if [ "$MA" -ge "$NEED_KB" ] && [ "$SC" != "Awake" ]; then
    echo "P89W READY mem_avail $MA screen $SC focus ${FG:-none} tzmax ${TZ:-?}"
    exit 0
fi
echo "P89W NOT_READY mem_avail $MA need $NEED_KB screen $SC focus ${FG:-none} tzmax ${TZ:-?}"
exit 1
