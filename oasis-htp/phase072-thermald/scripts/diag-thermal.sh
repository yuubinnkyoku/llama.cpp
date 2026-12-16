#!/usr/bin/env bash
# W7.2 task A: read only diagnosis of the thermal daemon that force stops the Oasis app run.
# Nothing here writes to the device: no settings, no force stop, no reboot, no thermald change.
# The point is to separate a battery temperature threshold from a package level policy by
# looking at the daemon state, its log, the exit history and the framework thermal history.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w72/diag}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
mkdir -p "${OUT}"

grab() { local f="$1"; shift; command adb -s "${SERIAL}" shell "$@" > "${OUT}/${f}" 2>&1; echo "== ${f} $(wc -l < "${OUT}/${f}") lines"; }

echo "== connect"
command adb connect "${SERIAL}" 2>&1 | tail -1
for i in 1 2 3 4 5 6; do
  state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
  echo "wait ${i} state=${state:-none}"
  [ "${state}" = "device" ] && break
  sleep 5
done
[ "${state:-}" = "device" ] || { echo "device not reachable"; exit 4; }

grab 01-identity.txt "getprop ro.product.model; getprop ro.build.display.id; getprop ro.board.platform; cat /proc/uptime; date"
grab 02-battery.txt "dumpsys battery"
grab 03-power.txt "dumpsys power | head -60"
grab 04-thermalservice.txt "dumpsys thermalservice"
grab 05-services.txt "dumpsys -l | grep -i -E 'therm|perf|power'"
grab 06-thermprocs.txt "ps -A -o PID,PPID,RSS,NAME | grep -i -E 'therm|perf|boost'"
grab 07-exit-info.txt "dumpsys activity exit-info"
grab 08-exit-qwen4.txt "dumpsys activity exit-info com.box.gallery.qwen4"
grab 09-thermal-zones.txt "for z in /sys/class/thermal/thermal_zone*; do echo \"\$z \$(cat \$z/type 2>/dev/null) \$(cat \$z/temp 2>/dev/null)\"; done"
grab 10-props.txt "getprop | grep -i -E 'thermal|therm|tsens|overheat|game_mode|perf_'"
grab 11-setprops.txt "settings list global | grep -i -E 'thermal|power|game|perf'; settings list system | grep -i -E 'thermal|power|game|perf'"
grab 12-top.txt "dumpsys activity recents | grep -E 'Intent|realActivity' | head -20"
grab 13-logcat-thermal.txt "logcat -b all -d -v threadtime | grep -i -E 'thermald|thermal|tsens|overheat|skin_temp|batt_temp' | tail -3000"
grab 14-logcat-qwen4.txt "logcat -b all -d -v threadtime | grep -i -E 'qwen4|oasis' | tail -2000"
grab 15-logcat-kill.txt "logcat -b events -d -v threadtime | grep -E 'am_kill|am_proc_died|am_low_memory' | tail -300"
grab 16-vendor-thermal.txt "ls -la /data/vendor/ 2>&1 | head -30; ls -la /data/vendor/thermal* 2>&1 | head; ls -la /data/vendor/thermald 2>&1 | head"
grab 17-thermald-svc.txt "service list | grep -i -E 'therm|perf'; dumpsys thermald 2>&1 | head -80"
grab 18-cpu-freqs.txt "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo \"\$p \$(cat \$p/scaling_cur_freq 2>/dev/null) \$(cat \$p/scaling_max_freq 2>/dev/null)\"; done"
grab 19-memavail.txt "grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo"
grab 20-cgroup.txt "cat /proc/self/cgroup; dumpsys activity processes | grep -E 'mWakefulness|qwen4' | head"

echo "== done"
