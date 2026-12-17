#!/system/bin/sh
# One sample per second, run on the device so the host makes no round trip per sample.
# Same shape as the W7.2 sampler, but it watches the CLI instead of the app: the production run is
# llama-oasis, so the pid check and the VmSwap column follow that name. Every tenth tick it also
# holds the screen awake, which the unplugged run needs.
D=/data/local/tmp/oasis
Z=/sys/class/thermal
# zone numbers are fixed for a boot; the runner logs the type of each one it uses.
SKIN=$Z/thermal_zone63/temp
BATT_T=$Z/thermal_zone75/temp
NSPHVX=$Z/thermal_zone28/temp
NSPHMX=$Z/thermal_zone32/temp
DDR=$Z/thermal_zone47/temp
CPUZ=$Z/thermal_zone6/temp
PSY=/sys/class/power_supply/battery
rm -f "$D/stop.sample"
i=0
while [ ! -f "$D/stop.sample" ]; do
  i=$((i + 1))
  t=$(date +%H:%M:%S)
  bt=$(cat $PSY/temp 2>/dev/null)
  lv=$(cat $PSY/capacity 2>/dev/null)
  st=$(cat $PSY/status 2>/dev/null)
  sk=$(cat $SKIN 2>/dev/null)
  bz=$(cat $BATT_T 2>/dev/null)
  hv=$(cat $NSPHVX 2>/dev/null)
  hm=$(cat $NSPHMX 2>/dev/null)
  dd=$(cat $DDR 2>/dev/null)
  cz=$(cat $CPUZ 2>/dev/null)
  f0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)
  f6=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null)
  f7=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq 2>/dev/null)
  ma=$(sed -n 's/^MemAvailable: *\([0-9]*\) kB/\1/p' /proc/meminfo 2>/dev/null)
  l1=$(getprop sys.thermal.level1 2>/dev/null)
  l3=$(getprop sys.thermal.level3 2>/dev/null)
  cp=$(pidof llama-oasis 2>/dev/null)
  sw=""
  if [ -n "$cp" ]; then
    sw=$(sed -n 's/^VmSwap: *\([0-9]*\) kB/\1/p' /proc/$cp/status 2>/dev/null)
  fi
  echo "$t bt=$bt lv=$lv st=$st skin=$sk battz=$bz nspv=$hv nsph=$hm ddr=$dd cpu0z=$cz f0=$f0 f6=$f6 f7=$f7 ma=$ma l1=$l1 l3=$l3 cli=$cp swap=$sw"
  if [ $((i % 10)) -eq 0 ]; then
    w=$(dumpsys power 2>/dev/null | sed -n 's/.*mWakefulness=//p' | head -1)
    echo "$t wake=$w"
    [ "$w" = "Awake" ] || input keyevent KEYCODE_WAKEUP >/dev/null 2>&1
  fi
  sleep 1
done
