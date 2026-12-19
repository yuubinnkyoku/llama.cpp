#!/system/bin/sh
# Phase 89: device inventory before the session.
set -u
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf

echo "P89I_UNAME $(uname -a | tr '\n' ' ')"
echo "P89I_MEM $(grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo | tr '\n' ' ')"
echo "P89I_DF_DATA $(df -h /data | tail -1 | tr '\n' ' ')"
echo "P89I_DF_TMP $(df -h /data/local/tmp | tail -1 | tr '\n' ' ')"
if [ -f "$M" ]; then
    echo "P89I_MODEL size $(stat -c %s "$M") mtime $(stat -c %Y "$M")"
else
    echo "P89I_MODEL missing $M"
fi
echo "P89I_MODELS_DIR $(ls -l /data/local/tmp/llama.cpp/models 2>/dev/null | tr '\n' '|')"
echo "P89I_C89 $(ls -l $D 2>/dev/null | tr '\n' '|')"
echo "P89I_THERMAL $(for z in /sys/class/thermal/thermal_zone*/temp; do printf '%s=%s ' "$(basename "$(dirname "$z")")" "$(cat "$z" 2>/dev/null)"; done)"
echo "P89I_UPTIME $(cut -d' ' -f1 /proc/uptime) CAP0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null)"
echo "P89I_ORPHANS $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P89I_DONE"
