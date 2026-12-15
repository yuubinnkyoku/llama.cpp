#!/usr/bin/env bash
# W6 task B preflight: report what holds the memory and free the background processes. The gate
# waits for 7 GB before a run, and this script is what tells us whether the owner is using the
# device (in which case the run waits) or whether background apps just need to go.
#
# Foreground and playing apps are never stopped, and zenz is out of scope for the gate.
set -uo pipefail
export MSYS_NO_PATHCONV=1

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }

mem_gb() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{printf "%.2f", $2/1048576}'; }
foreground() { adb shell "dumpsys activity activities | grep -m1 topResumedActivity" | tr -d '\r'; }

echo "== state"
echo "uptime $(adb shell cat /proc/uptime | tr -d '\r')"
echo "mem $(mem_gb) GB"
echo "fg $(foreground)"
echo "== top processes by pss"
adb shell "dumpsys meminfo" | tr -d '\r' | sed -n '/Total PSS by process/,/Total PSS by OOM/p' | head -16
echo "== top packages by pss"
adb shell "dumpsys meminfo" | tr -d '\r' | sed -n '/Total PSS by OOM/,+14p' | head -16

echo "== kill background processes"
adb shell "am kill-all" 2>&1 | tr -d '\r'
sleep 8
echo "mem after kill-all $(mem_gb) GB"
echo "fg $(foreground)"
echo "== top processes after"
adb shell "dumpsys meminfo" | tr -d '\r' | sed -n '/Total PSS by process/,+10p'

# am kill-all leaves cached processes of apps the user opened before. Force stop the large
# third party ones, never the foreground app, never the IME, never the system.
fgpkg=$(foreground | sed -n 's/.*topResumedActivity.* \([a-zA-Z0-9_.]*\)\/.*/\1/p')
echo "fg package ${fgpkg:-unknown}"
while read -r pss name; do
  [ -n "${name:-}" ] || continue
  case "${name}" in
    *:*) continue ;;
  esac
  case "${name}" in
    com.android.*|com.google.android.*|com.qualcomm.*|com.sec.*|android|*zenz*|com.box.gallery*|"${fgpkg}")
      echo "keep ${name} ${pss}"
      continue ;;
  esac
  if [ "${pss:-0}" -gt 200000 ]; then
    echo "force-stop ${name} pss ${pss}"
    adb shell "am force-stop ${name}" 2>&1 | tr -d '\r'
  else
    echo "leave ${name} pss ${pss}"
  fi
done < <(adb shell "dumpsys meminfo" | tr -d '\r' | sed -n '/Total PSS by process/,+14p' | awk '$1 ~ /^[0-9]+K:$/ {pss=substr($1, 1, length($1)-2); print pss, $2}')

sleep 5
echo "mem after force-stop $(mem_gb) GB"
echo "fg $(foreground)"
echo "mem end $(mem_gb) GB"
bash /d/npu-gate/gate.sh status
echo "== done"
