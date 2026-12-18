#!/system/bin/sh
# One sample per second, run on the device so the host makes no round trip per sample.
# The W7.1 trace lost 7 of 8 samples because every sample was twelve adb calls, which also put load
# on the very cores the run needs. This sampler reads sysfs only, plus two dumpsys every tenth tick.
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
  ma=$(sed -n 's/^MemAvailable: *\([0-9]*\) kB/\1/p' /proc/meminfo 2>/dev/null)
  l1=$(getprop sys.thermal.level1 2>/dev/null)
  l3=$(getprop sys.thermal.level3 2>/dev/null)
  cp=$(pidof liboasis_cli.so 2>/dev/null)
  ap=$(pidof com.box.gallery.qwen4 2>/dev/null)
  echo "$t bt=$bt lv=$lv st=$st skin=$sk battz=$bz nspv=$hv nsph=$hm ddr=$dd cpu0z=$cz f0=$f0 f6=$f6 ma=$ma l1=$l1 l3=$l3 cli=$cp app=$ap"
  if [ $((i % 10)) -eq 0 ]; then
    w=$(dumpsys power 2>/dev/null | sed -n 's/.*mWakefulness=//p' | head -1)
    g=$(dumpsys activity activities 2>/dev/null | sed -n 's/.*topResumedActivity=ActivityRecord{[^ ]* [^ ]* \([^ ]*\).*/\1/p' | head -1)
    echo "$t wake=$w top=$g"
  fi
  sleep 1
done
