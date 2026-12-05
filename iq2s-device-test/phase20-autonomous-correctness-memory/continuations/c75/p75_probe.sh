#!/usr/bin/env bash
# Phase 75 device probe: layout, model, standard libs, memory. Read-only.
set -u
ADB=adb
B=/data/local/tmp/c46-27b

echo "== gate: $(date +%H:%M:%S) =="
$ADB get-state
$ADB shell "uptime; grep -E 'MemAvailable|SwapFree|SwapTotal' /proc/meminfo; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"
echo "== $B =="
$ADB shell "ls -la $B | head -40"
echo "== $B/libs =="
$ADB shell "ls -la $B/libs | head -60"
echo "== model candidates =="
$ADB shell "find $B -maxdepth 3 -type f -size +1G -printf '%s %p\n' 2>/dev/null | head -10"
echo "== scripts =="
$ADB shell "ls $B/*.sh 2>/dev/null"
