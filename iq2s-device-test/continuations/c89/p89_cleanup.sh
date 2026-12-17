#!/system/bin/sh
# Phase 89: report the memory and thermal state before a measurement.
# The owner explicitly forbids killing apps (2026-12-17), so this script does not
# force-stop or kill anything by default. Set P89_ALLOW_KILL_ALL=1 to also run
# am kill-all, which only kills background processes Android considers safe and
# never the foreground app.
set -u
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }
tz() { for z in /sys/class/thermal/thermal_zone*/temp; do cat "$z" 2>/dev/null; done | sort -n | tail -1; }
focus() { dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1; }

echo "P89C before mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
echo "P89C focus $(focus)"

if [ "${P89_ALLOW_KILL_ALL:-0}" = "1" ]; then
    echo "P89C kill_all requested"
    am kill-all >/dev/null 2>&1
    sync >/dev/null 2>&1
    sleep 4
fi

echo "P89C after mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
echo "P89C focus_after $(focus)"
echo "P89C top $(ps -A -o RES,NAME | sort -n -r | head -6 | tr '\n' '|')"
echo "P89C orphans $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P89C_DONE"
