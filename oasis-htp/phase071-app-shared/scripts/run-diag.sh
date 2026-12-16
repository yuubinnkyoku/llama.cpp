#!/usr/bin/env bash
# W7.1 diagnosis after the aborted run: is anything of ours still up, what did the app write,
# and why did it go away.
set -uo pipefail
export MSYS_NO_PATHCONV=1
PKG=com.box.gallery.qwen4
EXT=/sdcard/Android/data/${PKG}/files

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status

echo "== processes"
adb shell "ps -A | grep -iE 'oasis|qwen4'" | tr -d '\r'
echo "== services"
adb shell "dumpsys activity services ${PKG} 2>/dev/null | grep -E 'ServiceRecord|isForeground|app='" | tr -d '\r' | head -6
echo "== filesDir frames"
adb shell "run-as ${PKG} ls -l files/oasis/frames 2>&1 | tail -20" | tr -d '\r'
echo "== filesDir frame md5"
adb shell "run-as ${PKG} md5sum files/oasis/frames/frame_f0*.bin 2>&1" | tr -d '\r'
echo "== native log tail"
adb shell "run-as ${PKG} tail -12 files/oasis_native.log 2>&1" | tr -d '\r'
echo "== native log size"
adb shell "run-as ${PKG} stat -c '%s %y' files/oasis_native.log 2>&1" | tr -d '\r'
echo "== mirror"
adb shell "ls -l ${EXT}/oasis-out 2>/dev/null | tail -6" | tr -d '\r'
echo "== exit info"
adb shell "dumpsys activity exit-info ${PKG} 2>/dev/null" | tr -d '' | head -40
echo "== usage stats last"
adb shell "dumpsys usagestats 2>/dev/null | grep -iE 'qwen4|mifavor|newpipe' | tail -8" | tr -d ''
echo "== logcat kill and crash lines"
adb shell "logcat -d -b main,system,crash -t 3000 2>/dev/null | grep -iE 'qwen4|BoxOasis|lmkd|lowmemory|Killing|ANR' | tail -30" | tr -d '\r'
echo "== mem"
adb shell "grep -E 'MemAvailable|SwapFree' /proc/meminfo" | tr -d '\r' | tr -s ' '
echo "== uptime $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status
echo "== done"
