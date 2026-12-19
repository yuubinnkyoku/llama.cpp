#!/system/bin/sh
# Phase 91: memory state report before a measurement.
# No force-stop, and am kill-all is off by default (Phase 91 instruction).
# P91_ALLOW_KILL_ALL=1 enables am kill-all only (never force-stop).
set -u
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }
tz() { for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1; }

echo "P91C before mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
if [ "${P91_ALLOW_KILL_ALL:-0}" = "1" ]; then
    am kill-all >/dev/null 2>&1
    sleep 4
fi
echo "P91C after mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout) tzmax $(tz)"
echo "P91C top $(ps -A -o RES,NAME | sort -n -r | head -5 | tr '\n' '|')"
echo "P91C orphans $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P91C_DONE"
