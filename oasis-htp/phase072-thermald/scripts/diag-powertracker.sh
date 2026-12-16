#!/usr/bin/env bash
# W7.2 task A third pass: the ZTE power tracker, which is the service that judges a package by its
# power draw. Read only dumps, no warning is raised and no ignore list is touched.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w72/diag3}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
UID_OASIS="${UID_OASIS:-11165}"
mkdir -p "${OUT}"

grab() { local f="$1"; shift; command adb -s "${SERIAL}" shell "$@" > "${OUT}/${f}" 2>&1; echo "== ${f} $(wc -l < "${OUT}/${f}") lines"; }

state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "device not reachable"; exit 4; }

grab 01-powertracker-dump.txt "dumpsys powertracker dump"
grab 02-powertracker-base.txt "dumpsys powertracker baseinfo"
grab 03-powertracker-api.txt "dumpsys powertracker api ${UID_OASIS}"
grab 04-battery-now.txt "dumpsys battery | grep -E 'level|temperature|Charging|AC powered|USB powered|status'"
grab 05-thermal-now.txt "for z in skin-msm-therm batt-therm nsphvx-0 nsphvx-1 nsphmx-0 ddr cpu-0-0-1; do for d in /sys/class/thermal/thermal_zone*; do [ \"\$(cat \$d/type 2>/dev/null)\" = \"\$z\" ] && echo \"\$z \$(cat \$d/temp 2>/dev/null)\"; done; done"
grab 06-levels.txt "getprop sys.thermal.level1; getprop sys.thermal.level3; getprop vendor.thermal.mode_cur"
grab 07-topapp.txt "dumpsys activity activities | grep -E 'topResumedActivity|ResumedActivity' | head -5"
grab 08-logcat-thermald.txt "logcat -d -v threadtime | grep -i -E 'thermald|thermal|powertracker|zperfcube' | tail -200"

echo "== done"
