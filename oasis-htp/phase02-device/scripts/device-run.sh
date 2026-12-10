#!/system/bin/sh
# Run one command and sample memory every second. The samplers run next to the model
# process so the swap guard and the MemAvailable curve come from the same run.
# usage: run.sh <outdir> <command...>
OUT=$1
shift
mkdir -p "$OUT"
: > "$OUT/mem.log"
: > "$OUT/proc.log"

( while true; do
    echo "$(date +%s) $(grep MemAvailable /proc/meminfo | tr -s ' ' | cut -d' ' -f2) $(grep SwapFree /proc/meminfo | tr -s ' ' | cut -d' ' -f2) $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null) $(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null) $(cat /sys/class/backlight/*/brightness 2>/dev/null | head -1)"
    sleep 1
  done ) > "$OUT/mem.log" 2>&1 &
SPID=$!

# nohup so an adb transport drop does not kill the run through SIGHUP
nohup "$@" > "$OUT/run.log" 2>&1 &
PID=$!
echo "$PID" > "$OUT/pid"
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
    if [ -r "/proc/$PID/status" ]; then
        RSS=$(grep VmRSS "/proc/$PID/status" | tr -s ' ' | cut -d' ' -f2)
        SW=$(grep VmSwap "/proc/$PID/status" | tr -s ' ' | cut -d' ' -f2)
        echo "$(date +%s) $RSS $SW" >> "$OUT/proc.log"
        [ "$SW" -gt "$PEAK" ] && PEAK=$SW
    fi
    sleep 1
done
wait "$PID"
RC=$?
kill "$SPID" 2>/dev/null
echo "$RC" > "$OUT/rc"
echo "rc $RC, swap peak $PEAK kB" >> "$OUT/run.log"
exit 0
