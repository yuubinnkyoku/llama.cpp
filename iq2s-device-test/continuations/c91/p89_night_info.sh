#!/system/bin/sh
# Phase 89 night window: report the state that has to be the same for a fair run.
set -u
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
tzlist() { for z in 0 1 2 7 8 9 90 91; do printf 'tz%s=%s ' "$z" "$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)"; done; }
focus() { dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1; }
screen() { dumpsys power 2>/dev/null | sed -n 's/.*mWakefulness=\([A-Za-z]*\).*/\1/p' | head -1; }
battery() { dumpsys battery 2>/dev/null | sed -n 's/^  \(level\|temperature\): /\1=/p' | tr '\n' ' '; }

echo "P89N time $(date '+%F %T') uptime $(cut -d' ' -f1 /proc/uptime)"
echo "P89N screen $(screen) focus $(focus)"
echo "P89N mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(awk '/^pswpout /{print $2}' /proc/vmstat)"
echo "P89N tzmax $(tz) $(tzlist)"
echo "P89N battery $(battery)"
echo "P89N top $(ps -A -o RES,NAME | sort -n -r | head -8 | tr '\n' '|')"
echo "P89N orphans $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P89N cpufreq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null) max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null)"
echo "P89N_DONE"
