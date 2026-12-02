#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
$A shell "ps -A -o PID,ETIME,RSS,NAME --sort=-RSS 2>/dev/null | head -6; echo ---; for p in \$(ps -A -o PID,NAME 2>/dev/null | grep -i speech | awk '{print \$1}'); do echo PID=\$p; cat /proc/\$p/cmdline 2>/dev/null | tr '\\0' ' '; echo; done"