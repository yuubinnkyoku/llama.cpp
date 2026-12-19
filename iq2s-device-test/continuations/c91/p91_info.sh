#!/system/bin/sh
# Phase 91: device inventory (read-only): model sha, mem, battery, screen, cap, thermal.
set -u
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }

echo "P91I time $(date '+%F %T') uptime $(cut -d' ' -f1 /proc/uptime)"
echo "P91I mem $(grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo | tr '\n' ' ')"
echo "P91I model_bytes $(stat -c %s $M 2>/dev/null) sha $(sha256sum $M 2>/dev/null | cut -d' ' -f1)"
echo "P91I df $(df -h /data | tail -1 | tr '\n' ' ')"
echo "P91I battery $(dumpsys battery 2>/dev/null | grep -E 'level:|temperature:|status:|AC powered|USB powered|Wireless powered|health:' | tr '\n' ' ')"
echo "P91I screen $(dumpsys power 2>/dev/null | grep -o 'mWakefulness=[A-Za-z]*' | head -1)"
echo "P91I focus $(dumpsys window 2>/dev/null | grep -o 'mFocusedApp=.*' | head -1 | cut -c1-120)"
echo "P91I cap0 max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null) cur $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)"
echo "P91I cap6 max $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null) cur $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null)"
echo "P91I tzmax $(tz) $(tzlist)"
echo "P91I orphans $(ps -A -o PID,NAME | grep -iE 'llama|test-backend' | grep -v grep | tr '\n' '|')"
echo "P91I_DONE"
