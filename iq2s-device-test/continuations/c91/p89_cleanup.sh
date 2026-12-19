#!/system/bin/sh
# Phase 89: free memory before a measurement.
# The owner allows killing background processes (2026-12-17) but forbids killing
# the foreground app, so this script never force-stops a package. It only runs
# am kill-all, which kills background processes Android considers safe to kill
# and never the foreground app.
set -u
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }
focus() { dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1; }

echo "P89C before mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
echo "P89C focus $(focus)"

am kill-all >/dev/null 2>&1
sync >/dev/null 2>&1
sleep 4
am kill-all >/dev/null 2>&1
sync >/dev/null 2>&1
sleep 4

echo "P89C after mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
echo "P89C focus_after $(focus)"
echo "P89C top $(ps -A -o RES,NAME | sort -n -r | head -6 | tr '\n' '|')"
echo "P89C orphans $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P89C_DONE"
