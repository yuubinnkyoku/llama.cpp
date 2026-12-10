#!/usr/bin/env bash
# Reachability probe. Run it inside one gate call.
set -u
echo "== adb devices =="
adb devices -l
echo "== model =="
adb shell getprop ro.product.model 2>&1 | tr -d '\r'
adb shell getprop ro.build.version.release 2>&1 | tr -d '\r'
echo "== mem =="
adb shell cat /proc/meminfo 2>&1 | grep -E "MemTotal|MemAvailable|SwapTotal|SwapFree" | tr -d '\r'
echo "== cpu =="
adb shell "cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq" 2>&1 | tr -d '\r'
echo "== existing oasis procs =="
adb shell "ps -A | grep -i oasis" 2>&1 | tr -d '\r'
echo "== gate token =="
adb shell "cat /data/local/tmp/npu-gate/OWNER" 2>&1 | tr -d '\r'
