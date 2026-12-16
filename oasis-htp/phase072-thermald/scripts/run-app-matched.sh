#!/usr/bin/env bash
# W7.2 task B: one matched retry of the eight frame app run with the shared buffer.
#
# What is matched to the W6 run that completed (2026-12-16 03:31:32): the phone is on battery, not
# on the charger (W6 went 83 to 70 percent), the battery starts at 41.0 C or below (W6 started at
# 41.0 C), the screen stays awake, and the Oasis screen is the top activity. The time band is not
# matched, and the report says so.
#
# What is new against W7.1: one sample per second taken by a script on the device instead of twelve
# adb calls per sample, a logcat capture on the device for the whole run, no thermal framework
# override so the trace shows the true state, and an explicit record of the charging state.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w72/run}"
APK="${APK:-/d/tmp/oasis-w6/app-w71.apk}"
PKG=com.box.gallery.qwen4
D=/data/local/tmp/oasis
EXT=/sdcard/Android/data/${PKG}/files
ACT=${PKG}/com.box.gallery.oasis.OasisActivity
LIMIT_S="${LIMIT_S:-4500}"
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-100}"
COOL_C="${COOL_C:-410}"
COOL_WAIT="${COOL_WAIT:-2700}"
UNPLUG_WAIT="${UNPLUG_WAIT:-900}"
BIN_MD5=553fbe5c8bfb96757339e6fb10e46a14
DIT_SHA=88cd510c342e5f550a70cfb5b75d5feea24c1eee03e77d7143cddf0aded4137e
VAE_SHA=cd94f87edb14d2f83df667c926fce946b5c5447831f839918c957450d903ac01
W7_FRAMES="200c66cd3d51a26ffa853d44ab2e0efa e06f7ff6828e869edbfb879b70609371 4bb9cf7872c52303967d53725ef438b7 40cfb8aaa961429af9f0531a9ecc749a b43709bf3f6b65e451a900ac1cf6a0a1 91c2d223a3067c37dd87e85533897443 728b497d462e33b7afc29cad53bdc062 74a1ba35c5d7212c4fdd7c91d7b0377f"

mkdir -p "${OUT}"
SERIAL="${SERIAL:-100.108.106.81:5555}"
command adb connect "${SERIAL}" >/dev/null 2>&1
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
exout() { command adb -s "${SERIAL}" exec-out "$@"; }
win() { cygpath -m "$1"; }
echo "serial ${SERIAL} apk ${APK} limit ${LIMIT_S}s cool ${COOL_C}"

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
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
  adb shell "touch ${D}/stop.sample" >/dev/null 2>&1
}
trap restore EXIT

keep_awake
echo "== preflight awake"
for i in $(seq 1 10); do
  st=$(wake_state); echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }
echo "battery at start $(bstat)"
echo "uptime start $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status

# ---------------------------------------------------------------- on battery
echo "== wait for the phone to be on battery, at most ${UNPLUG_WAIT}s"
t0=$(date +%s); plugged=unknown
while :; do
  ac=$(adb shell "dumpsys battery | grep -m1 'AC powered'" | tr -d '\r' | sed 's/.*AC powered: //')
  plugged="${ac}"
  echo "ac=${ac} at $(date +%H:%M:%S) $(bstat)"
  [ "${ac}" = "false" ] && break
  [ $(($(date +%s) - t0)) -ge "${UNPLUG_WAIT}" ] && { echo "still plugged in, keeping it as a recorded deviation"; break; }
  sleep 30
done
echo "charging condition for this run: ac=${plugged}"

# ---------------------------------------------------------------- memory
echo "== free memory for the run"
adb shell "am force-stop ${PKG}" >/dev/null 2>&1
adb shell "pkill -f llama-oasis; pkill -f liboasis_cli.so" >/dev/null 2>&1
avail=0
for i in $(seq 1 80); do
  avail=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
  echo "mem ${i} $(awk -v k="${avail}" 'BEGIN{printf "%.2f GB", k/1048576}')"
  [ "${avail:-0}" -ge 7340032 ] && break
  case "${i}" in 6|12|24|36|48|60) adb shell "am kill-all" >/dev/null 2>&1 ;; esac
  sleep 15
done
if [ "${avail:-0}" -lt 7340032 ]; then
  echo "MemAvailable did not reach 7 GB, the device is in use. Report and stop."
  adb shell "ps -A -o RSS,NAME --sort=-RSS | head -8" | tr -d '\r'
  bash /d/npu-gate/gate.sh status
  exit 6
fi

# ---------------------------------------------------------------- cool start
echo "== wait for a cool start, target ${COOL_C} tenths of C (battery), at most ${COOL_WAIT}s"
t0=$(date +%s)
while :; do
  ct=$(adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r')
  sk=$(adb shell "cat /sys/class/thermal/thermal_zone63/temp" | tr -d '\r')
  echo "battery ${ct:-unknown} skin ${sk:-unknown} at $(date +%H:%M:%S)"
  [ -n "${ct:-}" ] && [ "${ct}" -le "${COOL_C}" ] && break
  [ $(($(date +%s) - t0)) -ge "${COOL_WAIT}" ] && { echo "no cool window, start anyway"; break; }
  sleep 30
done

# ---------------------------------------------------------------- deploy
echo "== install apk $(stat -c %s "${APK}") bytes md5 $(md5sum "${APK}" | awk '{print $1}')"
adb install -r -d -t "$(win "${APK}")" 2>&1 | tail -2
if [ -z "$(adb shell pm path ${PKG} | tr -d '\r')" ]; then
  echo "install did not land, uninstalling and retrying once"
  adb uninstall ${PKG} >/dev/null 2>&1
  adb install -r -d -t "$(win "${APK}")" 2>&1 | tail -2
fi
echo "pm path $(adb shell pm path ${PKG} | tr -d '\r')"
NLIB=$(adb shell "dumpsys package ${PKG} | grep -m1 legacyNativeLibraryDir=" | tr -d '\r' | sed 's/.*legacyNativeLibraryDir=//')
echo "nativeLibraryDir ${NLIB}"
LIBPATH=""
for cand in "${NLIB}/liboasis_cli.so" "${NLIB}/arm64/liboasis_cli.so"; do
  [ -n "$(adb shell "ls ${cand} 2>/dev/null" | tr -d '\r')" ] && { LIBPATH="${cand}"; break; }
done
[ -n "${LIBPATH}" ] || { echo "liboasis_cli.so is not in ${NLIB}, abort"; exit 5; }
echo "cli lib ${LIBPATH} md5 $(adb shell "md5sum ${LIBPATH}" | tr -d '\r' | awk '{print $1}') want ${BIN_MD5}"

echo "== deployed weights"
for pair in "oasis-dit-f32.gguf:2431796992" "oasis-vae-f32.gguf:916999424"; do
  name=${pair%%:*}; want=${pair##*:}
  have=$(adb shell "stat -c %s ${EXT}/oasis/${name} 2>/dev/null" | tr -d '\r')
  echo "deployed ${name} ${have:-missing} (want ${want})"
  [ "${have:-0}" = "${want}" ] || { echo "size mismatch for ${name}, abort"; exit 5; }
done
echo "dit $(adb shell "sha256sum ${EXT}/oasis/oasis-dit-f32.gguf" | tr -d '\r' | awk '{print $1}') want ${DIT_SHA}"
echo "vae $(adb shell "sha256sum ${EXT}/oasis/oasis-vae-f32.gguf" | tr -d '\r' | awk '{print $1}') want ${VAE_SHA}"

# ---------------------------------------------------------------- samplers
echo "== sampler and logcat on the device"
adb push "$(win "${ROOT}/oasis-htp/phase072-thermald/scripts/device-sampler.sh")" "${D}/sample.sh" >/dev/null 2>&1
adb shell "sed -i 's/\r$//' ${D}/sample.sh" >/dev/null 2>&1
adb shell "rm -f ${D}/trace.txt ${D}/run.logcat ${D}/events.logcat ${D}/stop.sample" >/dev/null 2>&1
adb shell "setsid sh ${D}/sample.sh > ${D}/trace.txt 2>&1 < /dev/null &" >/dev/null 2>&1
adb shell "setsid logcat -b main -b system -v threadtime > ${D}/run.logcat 2>&1 < /dev/null &" >/dev/null 2>&1
adb shell "setsid logcat -b events -v threadtime > ${D}/events.logcat 2>&1 < /dev/null &" >/dev/null 2>&1
sleep 10
tlines=$(adb shell "wc -l < ${D}/trace.txt" | tr -d '\r')
if [ "${tlines:-0}" -lt 3 ]; then
  echo "setsid sampler produced ${tlines:-0} lines, retrying with nohup"
  adb shell "rm -f ${D}/trace.txt" >/dev/null 2>&1
  adb shell "nohup sh ${D}/sample.sh > ${D}/trace.txt 2>&1 &" >/dev/null 2>&1
  sleep 10
  tlines=$(adb shell "wc -l < ${D}/trace.txt" | tr -d '\r')
fi
echo "trace lines ${tlines:-0} logcat lines $(adb shell "wc -l < ${D}/run.logcat" | tr -d '\r') events lines $(adb shell "wc -l < ${D}/events.logcat" | tr -d '\r')"
echo "== sensor map"
adb shell "for z in 63 75 28 32 47 6; do echo \"zone\$z \$(cat /sys/class/thermal/thermal_zone\$z/type) \$(cat /sys/class/thermal/thermal_zone\$z/temp)\"; done" | tr -d '\r'

# ---------------------------------------------------------------- run
logtail() { exout run-as ${PKG} tail -c +$((SIZE0 + 1)) files/oasis_native.log 2>/dev/null | tr -d '\r'; }
clilive() { adb shell "pidof liboasis_cli.so" | tr -d '\r'; }
applive() { adb shell "pidof ${PKG}" | tr -d '\r'; }

shot() {
  local top
  top=$(adb shell "dumpsys activity activities | grep -m1 topResumedActivity" | tr -d '\r')
  echo "shot $1 top ${top}"
  case "${top}" in
    *OasisActivity*) adb shell "screencap -p /data/local/tmp/$1" >/dev/null 2>&1
                     adb pull "/data/local/tmp/$1" "$(win "${OUT}/$1")" >/dev/null 2>&1
                     echo "shot $1 size $(stat -c %s "${OUT}/$1" 2>/dev/null || echo missing)" ;;
    *) echo "shot $1 skipped, the Oasis screen is not in front" ;;
  esac
}

SIZE0=$(adb shell "run-as ${PKG} stat -c %s files/oasis_native.log 2>/dev/null" | tr -d '\r')
SIZE0=${SIZE0:-0}
echo "cli log already ${SIZE0} bytes, only the bytes after it count"
adb shell "run-as ${PKG} rm -rf files/oasis/frames" >/dev/null 2>&1
adb shell "run-as ${PKG} ls files/oasis/frames 2>/dev/null" | tr -d '\r' | sed 's/^/stale frame: /'

echo "== start ${ACT} at $(date +%H:%M:%S) mem $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
adb shell "am start -W -n ${ACT} --ei frames ${FRAMES} --ei steps ${STEPS} --ez autostart true" 2>&1 | tr -d '\r'
sleep 30
echo "== shared memory line: $(adb shell "run-as ${PKG} grep -m1 'activations in shared memory' files/oasis_native.log 2>/dev/null" | tr -d '\r')"

t=0; last=0; shot1=0; shot2=0; gone=0
while :; do
  sleep 10; t=$((t + 10))
  if ! adb shell true >/dev/null 2>&1; then
    echo "t=${t}s adb down, restarting the server"; adb start-server >/dev/null 2>&1; sleep 5; continue
  fi
  tail=$(logtail)
  prog=$(printf '%s\n' "${tail}" | grep -E '^progress ' | tail -1)
  done_line=$(printf '%s\n' "${tail}" | grep -E '^(PASS|FAIL):' | tail -1)
  frames=$(adb shell "run-as ${PKG} ls files/oasis/frames 2>/dev/null" | tr -d '\r' | grep -c '\.bin$')
  alive=$(clilive); app=$(applive)
  if [ -n "${alive}" ] || [ -n "${app}" ]; then gone=0; else gone=$((gone + 1)); fi
  if [ "${t}" -ge "${last}" ]; then
    echo "t=${t}s frames=${frames:-0} cli=${alive:-none} app=${app:-none} $(bstat) progress: ${prog:-none}"
    last=$((last + 120))
  fi
  [ "${shot1}" = 0 ] && [ "${t}" -ge 90 ] && { shot shot-1.png; shot1=1; }
  [ "${shot2}" = 0 ] && [ "${frames:-0}" -ge 2 ] && { shot shot-2.png; shot2=1; }
  [ -n "${done_line}" ] && { echo "run finished: ${done_line}"; break; }
  [ "${gone}" -ge 6 ] && { echo "app and cli gone for six samples, run over"; break; }
  [ "${t}" -ge "${LIMIT_S}" ] && { echo "limit reached"; break; }
done

sleep 8
echo "== after the run, stopping the samplers"
adb shell "touch ${D}/stop.sample" >/dev/null 2>&1
sleep 3
adb shell "pkill -f logcat" >/dev/null 2>&1
shot shot-end.png

# ---------------------------------------------------------------- evidence
echo "== exit info"
adb shell "dumpsys activity exit-info ${PKG}" | tr -d '\r' | head -20 | tee "${OUT}/exit-info.txt"
echo "== htp session lines"
adb shell "run-as ${PKG} grep -m3 -E 'HTP0 new session|htp matmul nodes|activations in shared' files/oasis_native.log" | tr -d '\r'
echo "== window times"
adb shell "run-as ${PKG} grep -E '^window ' files/oasis_native.log" | tr -d '\r' | tee "${OUT}/windows.txt"
echo "== log tail"
logtail
echo "== frames on device"
adb shell "run-as ${PKG} ls -l files/oasis/frames" | tr -d '\r' | grep '\.bin$'
got=$(adb shell "for f in 00 01 02 03 04 05 06 07; do run-as ${PKG} md5sum files/oasis/frames/frame_f\$f.bin 2>/dev/null | cut -d' ' -f1; done" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//')
echo "got  ${got}"
echo "want ${W7_FRAMES}"
[ "${got}" = "${W7_FRAMES}" ] && echo "FRAMES MATCH the W7 shared arm" || echo "FRAMES DIFFER from the W7 shared arm"
echo "${got}" > "${OUT}/frame-md5.txt"

echo "== pull trace and logs"
adb pull "${D}/trace.txt" "$(win "${OUT}/trace.txt")" >/dev/null 2>&1; echo "trace $(stat -c %s "${OUT}/trace.txt" 2>/dev/null || echo missing) bytes"
adb pull "${D}/run.logcat" "$(win "${OUT}/run.logcat")" >/dev/null 2>&1; echo "logcat $(stat -c %s "${OUT}/run.logcat" 2>/dev/null || echo missing) bytes"
adb pull "${D}/events.logcat" "$(win "${OUT}/events.logcat")" >/dev/null 2>&1; echo "events $(stat -c %s "${OUT}/events.logcat" 2>/dev/null || echo missing) bytes"

mkdir -p "${OUT}/app-frames"
for n in 00 01 02 03 04 05 06 07; do
  exout run-as ${PKG} cat "files/oasis/frames/frame_f${n}.bin" > "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null
  echo "pull f${n} size $(stat -c %s "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null || echo missing)"
done

echo "== trace summary"
if [ -f "${OUT}/trace.txt" ]; then
  tr -d '\r' < "${OUT}/trace.txt" > "${OUT}/trace-clean.txt"
  n=$(grep -c 'bt=' "${OUT}/trace-clean.txt")
  btmax=$(sed -n 's/.* bt=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  btmin=$(sed -n 's/.* bt=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | head -1)
  skmax=$(sed -n 's/.* skin=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  nvmax=$(sed -n 's/.* nspv=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | tail -1)
  mamn=$(sed -n 's/.* ma=\([0-9]*\).*/\1/p' "${OUT}/trace-clean.txt" | sort -n | head -1)
  echo "samples ${n} battery ${btmin} to ${btmax} tenths C, skin max ${skmax}, nsphvx max ${nvmax}, mem min ${mamn} kB"
  echo "samples with no cli pid: $(grep -c 'cli= ' "${OUT}/trace-clean.txt")"
  echo "sample span $(head -1 "${OUT}/trace-clean.txt" | cut -d' ' -f1) to $(tail -1 "${OUT}/trace-clean.txt" | cut -d' ' -f1)"
  tail -3 "${OUT}/trace-clean.txt"
fi

echo "mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
echo "battery end $(bstat)"
echo "uptime end $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status
echo "== done"
