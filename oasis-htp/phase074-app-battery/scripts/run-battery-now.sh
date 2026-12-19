#!/usr/bin/env bash
# W7.4 second issue (2026-12-19 11:00): the owner removed the 03:00 to 04:00 window, so this
# variant starts as soon as the start conditions hold. Everything else is run-battery.sh: the
# phone must be on battery (AC powered false), level at or above 70, cooled, awake, and with
# 7 GB of MemAvailable. The charger wait is capped by UNPLUG_WAIT; after that it records
# NOT RUN and exits 9 without starting the app. The Box build is the W7 shared arm
# (app-w73.apk md5 83159aa8) and the W7 CLI (md5 553fbe5c).
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w74/run-now}"
APK="${APK:-/d/tmp/oasis-w73/app-w73.apk}"
PKG=com.box.gallery.qwen4
D=/data/local/tmp/oasis
EXT=/sdcard/Android/data/${PKG}/files
ACT=${PKG}/com.box.gallery.oasis.OasisActivity
LIMIT_S="${LIMIT_S:-4500}"
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-100}"
COOL_C="${COOL_C:-410}"
COOL_WAIT="${COOL_WAIT:-2700}"
START_AT="${START_AT:-}"   # no window: start as soon as the conditions hold
TARGET_AT="${TARGET_AT:-}"  # no target minute in this issue
LATEST_START=""
UNPLUG_WAIT="${UNPLUG_WAIT:-3600}"  # seconds to wait for the charger to be removed
BIN_MD5=553fbe5c8bfb96757339e6fb10e46a14
DIT_SHA=88cd510c342e5f550a70cfb5b75d5feea24c1eee03e77d7143cddf0aded4137e
VAE_SHA=cd94f87edb14d2f83df667c926fce946b5c5447831f839918c957450d903ac01
W7_FRAMES="200c66cd3d51a26ffa853d44ab2e0efa e06f7ff6828e869edbfb879b70609371 4bb9cf7872c52303967d53725ef438b7 40cfb8aaa961429af9f0531a9ecc749a b43709bf3f6b65e451a900ac1cf6a0a1 91c2d223a3067c37dd87e85533897443 728b497d462e33b7afc29cad53bdc062 74a1ba35c5d7212c4fdd7c91d7b0377f"

mkdir -p "${OUT}"
PROG="${OUT}/progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }
SERIAL="${SERIAL:-100.108.106.81:5555}"
command adb connect "${SERIAL}" >/dev/null 2>&1
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
exout() { command adb -s "${SERIAL}" exec-out "$@"; }
win() { cygpath -m "$1"; }
adb_up() { local i; for i in 1 2 3; do adb shell true >/dev/null 2>&1 && return 0; adb start-server >/dev/null 2>&1; sleep 3; done; return 1; }
keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
wake_state() { adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'; }
bstat() { adb shell "dumpsys battery | grep -E 'AC powered|level|temperature|status|Charging state'" | tr -d '\r' | tr '\n' ' '; echo; }
restore() {
  touch "${OUT}/stop.watchdog" >/dev/null 2>&1
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
  adb shell "touch ${D}/stop.sample" >/dev/null 2>&1
}
trap restore EXIT

say "serial ${SERIAL} apk ${APK} limit ${LIMIT_S}s cool ${COOL_C} start_at [${START_AT}]"
say "uptime start $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1

# ---------------------------------------------------------------- night window
if [ -n "${START_AT}" ]; then
  say "hold until ${START_AT} for the night window"
  for i in $(seq 1 240); do
    now=$(date +%H:%M:%S)
    if ! [[ "${now}" < "${START_AT}" ]]; then break; fi
    sleep 15
  done
  say "window open at $(date +%H:%M:%S)"
fi

keep_awake

# ---------------------------------------------------------------- wake watchdog
# On battery the stay-on flag does not apply and the display drops into Dozing within seconds.
# W6 kept it awake by sending KEYCODE_WAKEUP every second from its 1 Hz clock loop. This host
# side watchdog does the same for the whole rest of the script. The gap left by the 10 s run
# loop made the app startup take 60 s and the system killed it with an ANR (run 4, 12:33:45).
rm -f "${OUT}/stop.watchdog"
watchdog() {
  local i=0 wd
  while [ $i -lt 5400 ] && [ ! -f "${OUT}/stop.watchdog" ]; do
    wd=$(adb shell "dumpsys power 2>/dev/null | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    [ "${wd}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
    i=$((i + 1))
  done
}
watchdog &
WATCHDOG_PID=$!
say "wake watchdog pid ${WATCHDOG_PID}, 1 Hz"
say "== preflight awake"
for i in $(seq 1 10); do
  st=$(wake_state); say "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { say "cannot keep the screen awake, abort"; exit 6; }
say "battery at start $(bstat)"

# ---------------------------------------------------------------- start conditions
# The one condition this phase tests is the charger. A plugged phone is not run at all: W7.3 spent
# that attempt already. The tests are repeated just before the start.
past_latest() { return 1; }  # no start deadline in this issue
not_run() {
  say "NOT RUN: $*"
  echo "NOT RUN: $*" > "${OUT}/not-run.txt"
  bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
  exit 9
}
ac_state() { adb shell "dumpsys battery | grep -m1 'AC powered'" | tr -d '\r' | sed 's/.*AC powered: //'; }
level_state() { adb shell "dumpsys battery | grep -m1 'level:'" | tr -d '\r' | sed 's/.*level: //'; }
ac=$(ac_state); level=$(level_state)
say "conditions at $(date +%H:%M:%S): ac=${ac} level=${level} $(bstat)"
t0=$(date +%s)
while [ "${ac}" = "true" ]; do
  if [ $(($(date +%s) - t0)) -ge "${UNPLUG_WAIT}" ]; then not_run "still charging after ${UNPLUG_WAIT}s at level ${level}"; fi
  say "waiting for the charger to be removed, ac=${ac} level=${level} waited $(($(date +%s) - t0))s"
  wst=$(wake_state); [ "${wst}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  sleep 20
  ac=$(ac_state); level=$(level_state)
done
[ "${ac}" = "false" ] || not_run "cannot read the charger state: [${ac}]"
[ "${level:-0}" -ge 70 ] || not_run "battery level ${level} is below 70"
say "charging condition for this run: ac=${ac} level=${level}"

# ---------------------------------------------------------------- memory
say "== free memory for the run"
adb shell "am force-stop ${PKG}" >/dev/null 2>&1
adb shell "pkill -f llama-oasis; pkill -f liboasis_cli.so" >/dev/null 2>&1
avail=0
for i in $(seq 1 80); do
  avail=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
  say "mem ${i} $(awk -v k="${avail}" 'BEGIN{printf "%.2f GB", k/1048576}')"
  [ "${avail:-0}" -ge 7340032 ] && break
  if past_latest; then not_run "memory wait reached ${LATEST_START} with ${avail} kB"; fi
  case "${i}" in 6|12|24|36|48|60) adb shell "am kill-all" >/dev/null 2>&1 ;; esac
  sleep 15
done
if [ "${avail:-0}" -lt 7340032 ]; then
  say "MemAvailable did not reach 7 GB, the device is in use. Report and stop."
  adb shell "ps -A -o RSS,NAME --sort=-RSS | head -8" | tr -d '\r' >> "${PROG}"
  bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
  exit 6
fi

# ---------------------------------------------------------------- cool start
say "== wait for a cool start, target ${COOL_C} tenths of C (battery), at most ${COOL_WAIT}s"
t0=$(date +%s)
while :; do
  ct=$(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')
  sk=$(adb shell "cat /sys/class/thermal/thermal_zone63/temp" | tr -d '\r')
  say "battery ${ct:-unknown} skin ${sk:-unknown}"
  [ -n "${ct:-}" ] && [ "${ct}" -le "${COOL_C}" ] && break
  [ $(($(date +%s) - t0)) -ge "${COOL_WAIT}" ] && { say "no cool window, start anyway"; break; }
  if past_latest; then not_run "cool wait reached ${LATEST_START} at battery ${ct:-unknown}"; fi
  wst=$(wake_state); [ "${wst}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  sleep 30
done

# ---------------------------------------------------------------- deploy
say "== install apk $(stat -c %s "${APK}") bytes md5 $(md5sum "${APK}" | awk '{print $1}')"
adb install -r -d -t "$(win "${APK}")" 2>&1 | tail -2 >> "${PROG}"
if [ -z "$(adb shell pm path ${PKG} | tr -d '\r')" ]; then
  say "install did not land, uninstalling and retrying once"
  adb uninstall ${PKG} >/dev/null 2>&1
  adb install -r -d -t "$(win "${APK}")" 2>&1 | tail -2 >> "${PROG}"
fi
say "pm path $(adb shell pm path ${PKG} | tr -d '\r')"
NLIB=$(adb shell "dumpsys package ${PKG} | grep -m1 legacyNativeLibraryDir=" | tr -d '\r' | sed 's/.*legacyNativeLibraryDir=//')
say "nativeLibraryDir ${NLIB}"
LIBPATH=""
for cand in "${NLIB}/liboasis_cli.so" "${NLIB}/arm64/liboasis_cli.so"; do
  [ -n "$(adb shell "ls ${cand} 2>/dev/null" | tr -d '\r')" ] && { LIBPATH="${cand}"; break; }
done
[ -n "${LIBPATH}" ] || { say "liboasis_cli.so is not in ${NLIB}, abort"; exit 5; }
LIBMD5=$(adb shell "md5sum ${LIBPATH}" | tr -d '\r' | awk '{print $1}')
say "cli lib ${LIBPATH} md5 ${LIBMD5} want ${BIN_MD5}"

say "== deployed weights"
for pair in "oasis-dit-f32.gguf:2431796992" "oasis-vae-f32.gguf:916999424"; do
  name=${pair%%:*}; want=${pair##*:}
  have=$(adb shell "stat -c %s ${EXT}/oasis/${name} 2>/dev/null" | tr -d '\r')
  say "deployed ${name} ${have:-missing} (want ${want})"
  [ "${have:-0}" = "${want}" ] || { say "size mismatch for ${name}, abort"; exit 5; }
done
say "dit $(adb shell "sha256sum ${EXT}/oasis/oasis-dit-f32.gguf" | tr -d '\r' | awk '{print $1}') want ${DIT_SHA}"
say "vae $(adb shell "sha256sum ${EXT}/oasis/oasis-vae-f32.gguf" | tr -d '\r' | awk '{print $1}') want ${VAE_SHA}"

# ---------------------------------------------------------------- samplers
say "== sampler and logcat on the device"
adb push "$(win "${ROOT}/oasis-htp/phase074-app-battery/scripts/device-sampler.sh")" "${D}/sample.sh" >/dev/null 2>&1
adb shell "sed -i 's/\r$//' ${D}/sample.sh" >/dev/null 2>&1
adb shell "rm -f ${D}/trace.txt ${D}/run.logcat ${D}/events.logcat ${D}/stop.sample" >/dev/null 2>&1
adb shell "setsid sh ${D}/sample.sh > ${D}/trace.txt 2>&1 < /dev/null &" >/dev/null 2>&1
adb shell "setsid logcat -b main -b system -v threadtime > ${D}/run.logcat 2>&1 < /dev/null &" >/dev/null 2>&1
adb shell "setsid logcat -b events -v threadtime > ${D}/events.logcat 2>&1 < /dev/null &" >/dev/null 2>&1
sleep 10
tlines=$(adb shell "wc -l < ${D}/trace.txt" | tr -d '\r')
if [ "${tlines:-0}" -lt 3 ]; then
  say "setsid sampler produced ${tlines:-0} lines, retrying with nohup"
  adb shell "rm -f ${D}/trace.txt" >/dev/null 2>&1
  adb shell "nohup sh ${D}/sample.sh > ${D}/trace.txt 2>&1 &" >/dev/null 2>&1
  sleep 10
  tlines=$(adb shell "wc -l < ${D}/trace.txt" | tr -d '\r')
fi
say "trace lines ${tlines:-0} logcat lines $(adb shell "wc -l < ${D}/run.logcat" | tr -d '\r') events lines $(adb shell "wc -l < ${D}/events.logcat" | tr -d '\r')"
say "== sensor map"
adb shell "for z in 63 75 28 32 47 6; do echo \"zone\$z \$(cat /sys/class/thermal/thermal_zone\$z/type) \$(cat /sys/class/thermal/thermal_zone\$z/temp)\"; done" | tr -d '\r' >> "${PROG}"

# ---------------------------------------------------------------- run
logtail() { exout run-as ${PKG} tail -c +$((SIZE0 + 1)) files/oasis_native.log 2>/dev/null | tr -d '\r'; }
clilive() { adb shell "pidof liboasis_cli.so" | tr -d '\r'; }
applive() { adb shell "pidof ${PKG}" | tr -d '\r'; }
shot() {
  local top focus
  top=$(adb shell "dumpsys activity activities | grep -m1 -E 'topResumedActivity|mResumedActivity'" | tr -d '\r')
  focus=$(adb shell "dumpsys window | grep -m1 -E 'mCurrentFocus|mFocusedApp'" | tr -d '\r')
  say "shot $1 top ${top} focus ${focus}"
  adb shell "screencap -p /data/local/tmp/$1" >/dev/null 2>&1
  adb pull "/data/local/tmp/$1" "$(win "${OUT}/$1")" >/dev/null 2>&1
  say "shot $1 size $(stat -c %s "${OUT}/$1" 2>/dev/null || echo missing)"
}

SIZE0=$(adb shell "run-as ${PKG} stat -c %s files/oasis_native.log 2>/dev/null" | tr -d '\r')
SIZE0=${SIZE0:-0}
say "cli log already ${SIZE0} bytes, only the bytes after it count"
adb shell "run-as ${PKG} rm -rf files/oasis/frames" >/dev/null 2>&1

# ---------------------------------------------------------------- target minute and final check
if [[ "$(date +%H:%M:%S)" < "${TARGET_AT}" ]]; then
  say "hold until ${TARGET_AT} to match the W6 start minute"
  while [[ "$(date +%H:%M:%S)" < "${TARGET_AT}" ]]; do
    wst=$(wake_state); [ "${wst}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 10
  done
fi
ac=$(ac_state); level=$(level_state)
ct=$(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')
say "final start conditions at $(date +%H:%M:%S): ac=${ac} level=${level} battery ${ct} tenths C"
[ "${ac}" = "false" ] || not_run "charger back on before start: ac=${ac}"
[ "${level:-0}" -ge 70 ] || not_run "battery level ${level} fell below 70 before start"
past_latest && not_run "clock passed ${LATEST_START} before start"

say "== start ${ACT} mem $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
adb shell "am start -W -n ${ACT} --ei frames ${FRAMES} --ei steps ${STEPS} --ez autostart true" 2>&1 | tr -d '\r' >> "${PROG}"
sleep 30
say "== shared memory line: $(adb shell "run-as ${PKG} grep -m1 'activations in shared memory' files/oasis_native.log 2>/dev/null" | tr -d '\r')"

t=0; last=0; shot1=0; shot2=0; gone=0
while :; do
  sleep 10; t=$((t + 10))
  if ! adb shell true >/dev/null 2>&1; then
    say "t=${t}s adb down, restarting the server"; adb start-server >/dev/null 2>&1; sleep 5; continue
  fi
  # On battery the stay-on flag does not apply, so nudge the wake state every tick like W6 did.
  wst=$(wake_state)
  if [ "${wst}" != "Awake" ]; then say "t=${t}s wake ${wst}, sending KEYCODE_WAKEUP"; adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; fi
  tail_now=$(logtail)
  prog=$(printf '%s\n' "${tail_now}" | grep -E '^progress ' | tail -1)
  done_line=$(printf '%s\n' "${tail_now}" | grep -E '^(PASS|FAIL):' | tail -1)
  frames=$(adb shell "run-as ${PKG} ls files/oasis/frames 2>/dev/null" | tr -d '\r' | grep -c '\.bin$')
  alive=$(clilive); app=$(applive)
  if [ -n "${alive}" ] || [ -n "${app}" ]; then gone=0; else gone=$((gone + 1)); fi
  if [ "${t}" -ge "${last}" ]; then
    say "t=${t}s frames=${frames:-0} cli=${alive:-none} app=${app:-none} wake=${wst} $(bstat) progress: ${prog:-none}"
    last=$((last + 120))
  fi
  [ "${shot1}" = 0 ] && [ "${t}" -ge 90 ] && { shot shot-1.png; shot1=1; }
  [ "${shot2}" = 0 ] && [ "${frames:-0}" -ge 2 ] && { shot shot-2.png; shot2=1; }
  [ -n "${done_line}" ] && { say "run finished: ${done_line}"; break; }
  [ "${gone}" -ge 6 ] && { say "app and cli gone for six samples, run over"; break; }
  [ "${t}" -ge "${LIMIT_S}" ] && { say "limit reached"; break; }
done

sleep 8
say "== after the run, stopping the samplers"
adb shell "touch ${D}/stop.sample" >/dev/null 2>&1
sleep 3
adb shell "pkill -f logcat" >/dev/null 2>&1
shot shot-end.png

# ---------------------------------------------------------------- evidence
adb shell "dumpsys activity exit-info ${PKG}" | tr -d '\r' | head -30 > "${OUT}/exit-info.txt"
say "== exit info"; cat "${OUT}/exit-info.txt" >> "${PROG}"
say "== htp session lines"
adb shell "run-as ${PKG} grep -m3 -E 'HTP0 new session|htp matmul nodes|activations in shared' files/oasis_native.log" | tr -d '\r' >> "${PROG}"
adb shell "run-as ${PKG} grep -E '^window ' files/oasis_native.log" | tr -d '\r' > "${OUT}/windows.txt"
cat "${OUT}/windows.txt" >> "${PROG}"
say "== frames on device"
adb shell "run-as ${PKG} ls -l files/oasis/frames" | tr -d '\r' | grep '\.bin$' >> "${PROG}"
got=$(adb shell "for f in 00 01 02 03 04 05 06 07; do run-as ${PKG} md5sum files/oasis/frames/frame_f\$f.bin 2>/dev/null | cut -d' ' -f1; done" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//')
say "got  ${got}"
say "want ${W7_FRAMES}"
if [ "${got}" = "${W7_FRAMES}" ]; then say "FRAMES MATCH the W7 shared arm"; else say "FRAMES DIFFER from the W7 shared arm"; fi
echo "${got}" > "${OUT}/frame-md5.txt"

say "== pull trace and logs"
adb pull "${D}/trace.txt" "$(win "${OUT}/trace.txt")" >/dev/null 2>&1; say "trace $(stat -c %s "${OUT}/trace.txt" 2>/dev/null || echo missing) bytes"
adb pull "${D}/run.logcat" "$(win "${OUT}/run.logcat")" >/dev/null 2>&1; say "logcat $(stat -c %s "${OUT}/run.logcat" 2>/dev/null || echo missing) bytes"
adb pull "${D}/events.logcat" "$(win "${OUT}/events.logcat")" >/dev/null 2>&1; say "events $(stat -c %s "${OUT}/events.logcat" 2>/dev/null || echo missing) bytes"

mkdir -p "${OUT}/app-frames"
for n in 00 01 02 03 04 05 06 07; do
  exout run-as ${PKG} cat "files/oasis/frames/frame_f${n}.bin" > "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null
  say "pull f${n} size $(stat -c %s "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null || echo missing)"
done

say "== trace summary"
if [ -f "${OUT}/trace.txt" ]; then
  tr -d '\r' < "${OUT}/trace.txt" > "${OUT}/trace-clean.txt"
  n=$(grep -c 'bt=' "${OUT}/trace-clean.txt")
  btmax=$(sed -n 's/.* bt=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  btmin=$(sed -n 's/.* bt=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | head -1)
  skmax=$(sed -n 's/.* skin=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  nvmax=$(sed -n 's/.* nspv=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  mamn=$(sed -n 's/.* ma=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | head -1)
  say "samples ${n} battery ${btmin} to ${btmax} tenths C, skin max ${skmax}, nsphvx max ${nvmax}, mem min ${mamn} kB"
  say "samples with no cli pid: $(grep -c 'cli= ' "${OUT}/trace-clean.txt")"
  say "sample span $(head -1 "${OUT}/trace-clean.txt" | cut -d' ' -f1) to $(tail -1 "${OUT}/trace-clean.txt" | cut -d' ' -f1)"
  tail -3 "${OUT}/trace-clean.txt" >> "${PROG}"
fi

say "mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
say "battery end $(bstat)"
say "uptime end $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
