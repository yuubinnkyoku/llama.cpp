#!/usr/bin/env bash
# W6 task B: install the final build, open the Oasis screen on the run that already finished, and
# take the screenshots the report needs. No run is started here.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w6}"
APK="${APK:-/d/tmp/oasis-w6/app-debug-final.apk}"
PKG=com.box.gallery.qwen4
ACT=${PKG}/com.box.gallery.oasis.OasisActivity
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
[ -n "${SERIAL:-}" ] || { echo "no device"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }

adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
sleep 2

echo "== install final apk $(md5sum "${APK}" | awk '{print $1}')"
adb install -r -d -t "$(win "${APK}")" 2>&1 | tail -2

echo "== open the screen without autostart"
adb shell "am start -W -n ${ACT}" 2>&1 | tr -d '\r'
sleep 6
echo "top $(adb shell "dumpsys activity activities | grep -m1 topResumedActivity" | tr -d '\r')"
for n in 1 2; do
  adb shell "screencap -p /data/local/tmp/ui-${n}.png" >/dev/null 2>&1
  adb pull "/data/local/tmp/ui-${n}.png" "$(win "${OUT}/ui-${n}.png")" >/dev/null 2>&1
  echo "ui-${n}.png $(stat -c %s "${OUT}/ui-${n}.png" 2>/dev/null || echo missing)"
  sleep 4
done
echo "== app frames still on disk"
adb shell "run-as ${PKG} ls files/oasis/frames" | tr -d '\r' | head -20
echo "mem $(adb shell 'grep MemAvailable /proc/meminfo' | tr -d '\r' | tr -s ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
