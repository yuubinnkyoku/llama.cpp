#!/usr/bin/env bash
# W7.2 task A second pass: the policy side. Read only: vendor thermal configuration, trip points,
# the ZTE power/performance services, and a check that logd has anything to say.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w72/diag2}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
mkdir -p "${OUT}"

grab() { local f="$1"; shift; command adb -s "${SERIAL}" shell "$@" > "${OUT}/${f}" 2>&1; echo "== ${f} $(wc -l < "${OUT}/${f}") lines"; }

state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "device not reachable"; exit 4; }

grab 01-vendor-etc-therm.txt "ls -la /vendor/etc | grep -i -E 'therm|perf|power'; echo ---; ls -la /vendor/etc/thermald 2>&1 | head -20"
grab 02-vendor-bin.txt "ls -la /vendor/bin | grep -i -E 'therm|perf' | head -20"
grab 03-thermald-cfg.txt "for f in /vendor/etc/thermal*.conf /vendor/etc/thermald*.conf /vendor/etc/thermald/*.conf /vendor/etc/thermald/*.xml; do echo \"### \$f\"; head -60 \"\$f\" 2>&1; done"
grab 04-trip-points.txt "for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type 2>/dev/null); trip=\"\"; for n in 0 1 2 3 4 5; do v=\$(cat \$z/trip_point_\${n}_temp 2>/dev/null); [ -n \"\$v\" ] && trip=\"\$trip \$n:\$v/\$(cat \$z/trip_point_\${n}_type 2>/dev/null)\"; done; pol=\$(cat \$z/policy 2>/dev/null); echo \"\$z \$t \$trip policy=\$pol\"; done"
grab 05-cooling.txt "for c in /sys/class/thermal/cooling_device*; do echo \"\$c \$(cat \$c/type 2>/dev/null) cur=\$(cat \$c/cur_state 2>/dev/null) max=\$(cat \$c/max_state 2>/dev/null)\"; done | head -80"
grab 06-powertracker.txt "dumpsys powertracker 2>&1 | head -120"
grab 07-performance.txt "dumpsys performance 2>&1 | head -80"
grab 08-zperfcube.txt "dumpsys zperfcubeservice 2>&1 | head -80"
grab 09-perfservice.txt "dumpsys vendor.perfservice 2>&1 | head -60"
grab 10-logd.txt "logcat -b all -g; echo ---; logcat -d -t 5 2>&1 | head -10; echo ---; ls -la /data/misc/logd 2>&1 | head -5"
grab 11-thermald-proc.txt "cat /proc/9647/cmdline 2>&1 | tr '\\0' ' '; echo; cat /proc/9647/status 2>&1 | head -8"
grab 12-thermal-props.txt "getprop | grep -E 'sys.thermal|vendor.thermal|persist.vendor.thermal|ro.vendor.thermal'"
grab 13-thermalstatus-cmd.txt "cmd thermalservice get-current-thermal-status 2>&1; cmd thermalservice get-cached-thermal-status 2>&1"
grab 14-dropbox.txt "dumpsys dropbox --print 2>&1 | head -40"
grab 15-loadavg.txt "cat /proc/loadavg; top -b -n 1 -m 8 2>/dev/null | head -15"

echo "== done"
