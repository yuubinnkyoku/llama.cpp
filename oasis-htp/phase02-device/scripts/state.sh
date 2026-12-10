#!/usr/bin/env bash
# Device state that the measurement record needs: storage, CPU clusters, thermal zones.
set -u
echo "== df =="
adb shell "df -h /data/local/tmp" 2>&1 | tr -d '\r'
echo "== cpu map =="
adb shell "for c in /sys/devices/system/cpu/cpu[0-9]*; do echo -n \"\$(basename \$c) \"; cat \$c/cpufreq/cpuinfo_max_freq; done" 2>&1 | tr -d '\r'
echo "== thermal =="
adb shell "for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type 2>/dev/null); v=\$(cat \$z/temp 2>/dev/null); echo \"\$t \$v\"; done" 2>&1 | tr -d '\r' | head -30
echo "== battery =="
adb shell dumpsys battery 2>&1 | tr -d '\r' | grep -E "level|status|temperature|AC powered|USB powered" 
echo "== governor =="
adb shell "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor" 2>&1 | tr -d '\r'
