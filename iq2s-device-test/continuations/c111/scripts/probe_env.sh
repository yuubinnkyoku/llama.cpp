#!/usr/bin/env bash
# c111 environment probe. Run only inside gate with --project c111.
set -u
ADB="${ADB:-/d/android-sdk/platform-tools/adb.exe}"
SER="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL required}"
echo "== c111 env probe $(date '+%F %T %Z') =="
"$ADB" -s "$SER" devices -l
"$ADB" -s "$SER" shell 'getprop ro.serialno; getprop ro.product.model; date; uptime; cat /proc/uptime; cat /proc/loadavg; grep -E "MemAvailable|MemTotal|SwapFree|SwapTotal" /proc/meminfo; grep pswpout /proc/vmstat; dumpsys battery | head -22; ps -A -o PID,RSS,NAME | sort -nrk2 | head -25; echo cap0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null); echo tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null); for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1'
