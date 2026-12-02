#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
$A shell "grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapFree):' /proc/meminfo; echo ---; uptime; echo ---; ps -A -o RSS,NAME --sort=-RSS 2>/dev/null | head -8; echo ---; pidof decode-probe; df -h /data | tail -1"