#!/usr/bin/env bash
# W7.3 evidence: what stopped the app at 03:46:56, and whether the same sweep hit other packages.
set -uo pipefail
export MSYS_NO_PATHCONV=1
OUT=${OUT_DIR:-/d/tmp/oasis-w73/evid}
SERIAL=${SERIAL:-100.108.106.81:5555}
DEV=/data/local/tmp/oasis
PKG=com.box.gallery.qwen4
mkdir -p "${OUT}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${OUT}/progress.txt"; }
command adb connect "${SERIAL}" >/dev/null 2>&1
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }

say "uptime $(adb shell cat /proc/uptime | tr -d '\r')"
adb shell "dumpsys activity exit-info" | tr -d '\r' > "${OUT}/exit-info-full.txt"
say "full exit-info $(wc -l < "${OUT}/exit-info-full.txt") lines"
grep -B1 -A3 "03:46:5" "${OUT}/exit-info-full.txt" > "${OUT}/kill-window.txt" 2>/dev/null || true
say "packages stopped by thermald in the 03:40 to 03:50 window:"
awk '/timestamp=2026-12-18 03:4[0-9]:/{t=$0} /description=stop/{if (t ~ /03:4[0-9]:/) print t" | "$0}' "${OUT}/exit-info-full.txt" > "${OUT}/sweep.txt"
cat "${OUT}/sweep.txt" >> "${OUT}/progress.txt"
say "sweep lines $(wc -l < "${OUT}/sweep.txt")"
adb shell "logcat -b main -b system -d -v threadtime" | tr -d '\r' | grep -iE "qwen4|thermald|Force stop|ANR in" | tail -120 > "${OUT}/logcat-kill.txt"
say "logcat kill lines $(wc -l < "${OUT}/logcat-kill.txt")"
adb shell "run-as ${PKG} tail -c 4000 files/oasis_native.log" | tr -d '\r' > "${OUT}/native-log-tail.txt"
say "native log tail $(wc -l < "${OUT}/native-log-tail.txt") lines"
say "battery $(adb shell "dumpsys battery | grep -E 'level|temperature|status|AC'" | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status >> "${OUT}/progress.txt" 2>&1
say "== done"
