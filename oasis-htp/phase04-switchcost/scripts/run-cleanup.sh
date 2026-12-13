#!/usr/bin/env bash
# W4 cleanup: the production A/B was stopped by hand, so check for the orphaned run and clear it
# before the next measurement. One gate call, nothing else.
set -uo pipefail
export MSYS_NO_PATHCONV=1

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"
echo "== before"
adb shell "ps -A | grep llama-oasis" | tr -d '\r'
adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r'
adb shell "pidof llama-oasis" | tr -d '\r'
echo "== stop"
adb shell "pkill -f llama-oasis" 2>&1 | tr -d '\r'
sleep 3
adb shell "pidof llama-oasis" | tr -d '\r'
echo "== after"
adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r'
adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r'
adb shell "settings put system screen_off_timeout 30000"
adb shell "svc power stayon false"
echo "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
bash /d/npu-gate/gate.sh status
echo "== done"
