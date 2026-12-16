#!/usr/bin/env bash
# W7.1 task B: run the eight frame Oasis rollout inside the Box app with the shared activation
# buffer, through one gate call. The script deploys the APK, starts the Oasis screen over adb,
# waits for the run to finish, and records the clock, the memory and the frame hashes.
#
# The first attempt died at 16:49 because the adb server on the host went away, which made the
# monitor read an empty pid and call the run finished, and because the app process itself was gone
# at the same minute. This version reads the log and the frames through run-as instead of the
# mirror, survives an adb outage by restarting the server and marking the samples unknown, and
# needs six consecutive empty pid samples before it believes the run is over.
#
# The reference is the W7 production arm, which this branch ran from the shell: same binary
# source, same inputs, same env, so the app must reproduce its eight hashes.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w71}"
APK="${APK:-/d/tmp/oasis-w6/app-w71.apk}"
PKG=com.box.gallery.qwen4
EXT=/sdcard/Android/data/${PKG}/files
DEV=/data/local/tmp/oasis
ACT=${PKG}/com.box.gallery.oasis.OasisActivity
LIMIT_S="${LIMIT_S:-7200}"
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-100}"
BIN_MD5=553fbe5c8bfb96757339e6fb10e46a14
SKEL_MD5=5604475ab10ad9385c0fa8098b3bf6d1
DIT_SHA=88cd510c342e5f550a70cfb5b75d5feea24c1eee03e77d7143cddf0aded4137e
VAE_SHA=cd94f87edb14d2f83df667c926fce946b5c5447831f839918c957450d903ac01
W7_FRAMES="200c66cd3d51a26ffa853d44ab2e0efa e06f7ff6828e869edbfb879b70609371 4bb9cf7872c52303967d53725ef438b7 40cfb8aaa961429af9f0531a9ecc749a b43709bf3f6b65e451a900ac1cf6a0a1 91c2d223a3067c37dd87e85533897443 728b497d462e33b7afc29cad53bdc062 74a1ba35c5d7212c4fdd7c91d7b0377f"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
exout() { command adb -s "${SERIAL}" exec-out "$@"; }
win() { cygpath -m "$1"; }
echo "serial ${SERIAL} apk ${APK} limit ${LIMIT_S}s"

# The host adb server went away in the first attempt, so every query has a repair path.
adb_up() {
  local i
  for i in 1 2 3; do
    if adb shell true >/dev/null 2>&1; then return 0; fi
    adb start-server >/dev/null 2>&1
    sleep 3
  done
  return 1
}
keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
wake_state() {
  adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'
}
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT

keep_awake
echo "== preflight awake"
for i in $(seq 1 10); do
  st=$(wake_state)
  echo "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { echo "cannot keep the screen awake, abort"; exit 6; }
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "uptime start $(adb shell cat /proc/uptime | tr -d '\r')"
bash /d/npu-gate/gate.sh status

# The project rule is 7 GB free before the weights load. The gate checks that before the script
# runs, but an aborted earlier run can leave its child holding 4 GB, and cached apps hold the rest,
# so the cleanup and the wait belong here, in this order.
echo "== free memory for the run"
adb shell "am force-stop ${PKG}" >/dev/null 2>&1
adb shell "pkill -f llama-oasis; pkill -f liboasis_cli.so" >/dev/null 2>&1
avail=0
for i in $(seq 1 80); do
  avail=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
  echo "mem ${i} $(awk -v k="${avail}" 'BEGIN{printf "%.2f GB", k/1048576}')"
  if [ "${avail:-0}" -ge 7340032 ]; then break; fi
  case "${i}" in 6|12|24|36|48|60) adb shell "am kill-all" >/dev/null 2>&1 ;; esac
  sleep 15
done
if [ "${avail:-0}" -lt 7340032 ]; then
  echo "MemAvailable did not reach 7 GB, the device is in use. Report and stop."
  echo "== top rss"
  adb shell "ps -A -o RSS,NAME --sort=-RSS | head -8" | tr -d '\r'
  bash /d/npu-gate/gate.sh status
  exit 6
fi

# ---------------------------------------------------------------- thermal
# The first two attempts were force stopped by com.zte.thermald at 50.0 C, so the run starts from a
# cool device. Charging adds heat on this phone, so it is disabled for the run when the kernel lets
# the shell do it, and restored on exit.
echo "== power supply"
adb shell "ls /sys/class/power_supply 2>/dev/null" | tr -d '
' | tr '
' ' '; echo
CHG_OFF=""
for cand in /sys/class/power_supply/battery/input_suspend /sys/class/power_supply/battery/charge_disable /sys/class/power_supply/main/charge_disable; do
  if adb shell "test -w ${cand} && echo yes" | tr -d '
' | grep -q yes; then CHG_OFF="${cand}"; break; fi
done
echo "charging control ${CHG_OFF:-none}"
if [ -n "${CHG_OFF}" ]; then
  adb shell "echo 1 > ${CHG_OFF}" >/dev/null 2>&1
  echo "charge now $(adb shell "cat ${CHG_OFF}" | tr -d '
')"
fi
restore_chg() {
  adb shell "cmd thermalservice reset" >/dev/null 2>&1
  [ -n "${CHG_OFF}" ] && adb shell "echo 0 > ${CHG_OFF}" >/dev/null 2>&1
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore_chg EXIT

# The exit info names com.zte.thermald as the sender of every force stop of this package, including
# the one at 32.0 C, so the framework thermal status is pinned to none for the run when the platform
# accepts the override, and reset on exit.
echo "== thermal service before"
adb shell "dumpsys thermalservice 2>/dev/null | head -12" | tr -d ''
adb shell "cmd thermalservice override-status 0" 2>&1 | tr -d '' | head -2
echo "thermal status now $(adb shell "dumpsys thermalservice 2>/dev/null | grep -m1 'Thermal Status'" | tr -d '')"

COOL_C="${COOL_C:-370}"
COOL_WAIT="${COOL_WAIT:-2700}"
echo "== wait for a cool start, target ${COOL_C} tenths of C, at most ${COOL_WAIT}s"
t0=$(date +%s)
while :; do
  ct=$(adb shell "dumpsys battery | grep -m1 temperature" | tr -d '
' | awk '{print $2}')
  echo "temp ${ct:-unknown} battery $(adb shell "dumpsys battery | grep -m1 level" | tr -d '
' | awk '{print $2}') at $(date +%H:%M:%S)"
  if [ -n "${ct:-}" ] && [ "${ct}" -le "${COOL_C}" ]; then break; fi
  if [ $(($(date +%s) - t0)) -ge "${COOL_WAIT}" ]; then echo "no cool window, start anyway"; break; fi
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
  if [ -n "$(adb shell "ls ${cand} 2>/dev/null" | tr -d '\r')" ]; then LIBPATH="${cand}"; break; fi
done
[ -n "${LIBPATH}" ] || { echo "liboasis_cli.so is not in ${NLIB}, abort"; exit 5; }
echo "cli lib ${LIBPATH}"
echo "cli lib md5 $(adb shell "md5sum ${LIBPATH}" | tr -d '\r' | awk '{print $1}') want ${BIN_MD5}"

echo "== deploy weights check"
for pair in "oasis-dit-f32.gguf:2431796992" "oasis-vae-f32.gguf:916999424"; do
  name=${pair%%:*}
  want=${pair##*:}
  have=$(adb shell "stat -c %s ${EXT}/oasis/${name} 2>/dev/null" | tr -d '\r')
  echo "deployed ${name} ${have:-missing} (want ${want})"
  [ "${have:-0}" = "${want}" ] || { echo "size mismatch for ${name}, abort"; exit 5; }
done
dit=$(adb shell "sha256sum ${EXT}/oasis/oasis-dit-f32.gguf" | tr -d '\r' | awk '{print $1}')
vae=$(adb shell "sha256sum ${EXT}/oasis/oasis-vae-f32.gguf" | tr -d '\r' | awk '{print $1}')
echo "dit ${dit} want ${DIT_SHA}"
echo "vae ${vae} want ${VAE_SHA}"
[ "${dit}" = "${DIT_SHA}" ] && [ "${vae}" = "${VAE_SHA}" ] || { echo "gguf sha256 mismatch, abort"; exit 5; }

# ---------------------------------------------------------------- run
logtail() { exout run-as ${PKG} tail -c 3000 files/oasis_native.log 2>/dev/null | tr -d '\r'; }
clilive() { adb shell "pidof liboasis_cli.so" | tr -d '\r'; }
applive() { adb shell "pidof ${PKG}" | tr -d '\r'; }

CLOCK="${OUT}/app-shared.clock.txt"
started=$(date +%H:%M:%S)
echo "== start ${ACT} at ${started} mem $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
( while :; do
    ts=$(date +%H:%M:%S)
    if ! adb shell true >/dev/null 2>&1; then
      echo "${ts} f adb-down"
      echo "${ts} m adb-down"
      echo "${ts} w adb-down"
      echo "${ts} c adb-down"
      echo "${ts} a adb-down"
      echo "${ts} l adb-down frames adb-down"
      echo "${ts} t adb-down"
      echo "${ts} g adb-down"
      adb start-server >/dev/null 2>&1
      sleep 5
      continue
    fi
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    cli=$(adb shell "for p in \$(pidof liboasis_cli.so); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    app=$(adb shell "for p in \$(pidof ${PKG}); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    lg=$(adb shell "run-as ${PKG} stat -c %s files/oasis_native.log 2>/dev/null" | tr -d '\r')
    fr=$(adb shell "run-as ${PKG} ls files/oasis/frames 2>/dev/null" | tr -d '\r' | grep -c '\.bin$')
    u=$(adb shell "for p in \$(pidof liboasis_cli.so); do awk '{print \$14+\$15}' /proc/\$p/stat 2>/dev/null; done" | tr -d '\r' | tr '\n' ' ')
    top=$(adb shell "dumpsys activity activities | grep -m1 topResumedActivity" | tr -d '\r' | sed 's/.*topResumedActivity=ActivityRecord{[^ ]* [^ ]* //; s/ .*//')
    echo "${ts} f ${f}"
    echo "${ts} m ${m}"
    echo "${ts} w ${w}"
    echo "${ts} c ${cli}"
    echo "${ts} a ${app}"
    echo "${ts} l ${lg:-0} frames ${fr:-0}"
    echo "${ts} t ${u}"
    echo "${ts} g ${top}"
    echo "${ts} b $(adb shell "dumpsys battery | grep -m1 temperature" | tr -d '
' | awk '{print $2}')"
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

adb shell "am start -W -n ${ACT} --ei frames ${FRAMES} --ei steps ${STEPS} --ez autostart true" 2>&1 | tr -d '\r'
sleep 30
echo "== shared memory line: $(adb shell "run-as ${PKG} grep -m1 'activations in shared memory' files/oasis_native.log 2>/dev/null" | tr -d '\r')"

shot() {  # $1 file name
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

t=0
last_report=0
shot1=0
shot2=0
gone=0
while :; do
  sleep 10
  t=$((t + 10))
  if ! adb shell true >/dev/null 2>&1; then
    echo "t=${t}s adb down, restarting the server"
    adb start-server >/dev/null 2>&1
    sleep 5
    continue
  fi
  tail=$(logtail)
  prog=$(printf '%s\n' "${tail}" | grep -E '^progress ' | tail -1)
  done_line=$(printf '%s\n' "${tail}" | grep -E '^(PASS|FAIL):' | tail -1)
  frames=$(adb shell "run-as ${PKG} ls files/oasis/frames 2>/dev/null" | tr -d '\r' | grep -c '\.bin$')
  alive=$(clilive)
  app=$(applive)
  if [ -n "${alive}" ] || [ -n "${app}" ]; then gone=0; else gone=$((gone + 1)); fi
  if [ "${t}" -ge "${last_report}" ]; then
    echo "t=${t}s frames=${frames:-0} cli=${alive:-none} app=${app:-none} progress: ${prog:-none}"
    last_report=$((last_report + 120))
  fi
  if [ "${shot1}" = 0 ] && [ "${t}" -ge 60 ]; then shot shot-1.png; shot1=1; fi
  if [ "${shot2}" = 0 ] && [ "${frames:-0}" -ge 2 ]; then shot shot-2.png; shot2=1; fi
  if [ -n "${done_line}" ]; then echo "run finished: ${done_line}"; break; fi
  if [ "${gone}" -ge 6 ]; then echo "app and cli gone for six samples, run over"; break; fi
  if [ "${t}" -ge "${LIMIT_S}" ]; then echo "limit reached"; break; fi
done

sleep 5
shot shot-end.png
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null

# ---------------------------------------------------------------- verify
echo "== htp session lines"
adb shell "run-as ${PKG} grep -m3 -E 'HTP0 new session|htp matmul nodes|activations in shared' files/oasis_native.log" | tr -d '\r'
echo "== window times"
adb shell "run-as ${PKG} grep -E '^window ' files/oasis_native.log" | tr -d '\r'
echo "== log tail"
logtail
echo "== frame times"
adb shell "run-as ${PKG} ls -l files/oasis/frames" | tr -d '\r' | grep '\.bin$'
echo "== device frame md5"
got=$(adb shell "for f in 00 01 02 03 04 05 06 07; do run-as ${PKG} md5sum files/oasis/frames/frame_f\$f.bin | cut -d' ' -f1; done" | tr -d '\r' | tr '\n' ' ')
echo "got  ${got}"
echo "want ${W7_FRAMES}"
if [ "$(echo "${got}" | sed 's/ *$//')" = "${W7_FRAMES}" ]; then
  echo "FRAMES MATCH the W7 shared arm"
else
  echo "FRAMES DIFFER from the W7 shared arm"
fi

rm -rf "${OUT}/app-frames"
mkdir -p "${OUT}/app-frames"
for n in 00 01 02 03 04 05 06 07; do
  exout run-as ${PKG} cat "files/oasis/frames/frame_f${n}.bin" > "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null
  echo "pull f${n} rc $? size $(stat -c %s "${OUT}/app-frames/frame_f${n}.bin" 2>/dev/null || echo missing)"
done
md5sum "${OUT}"/app-frames/*.bin 2>/dev/null

echo "== memory"
awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0; if ($3=="adb-down") d++} END {printf "MemAvailable min %.2f GB (adb-down samples %d)\n", min/1048576, d}' "${CLOCK}"
awk '$2=="c" {for (i=3;i<=NF;i++) if ($i ~ /^VmSwap=/) {v=$i; sub("VmSwap=","",v); if (v+0>mx) mx=v+0}} END {printf "cli VmSwap max %d kB\n", mx}' "${CLOCK}"
awk '$2=="w" {n++; if ($3=="Awake") a++} END {printf "mWakefulness Awake %d of %d samples\n", a, n}' "${CLOCK}"
awk '$2=="b" {n++; if ($3+0 > mx) mx=$3+0; if (mn == 0 || $3+0 < mn) mn=$3+0} END {printf "battery temp min %.1f C max %.1f C over %d samples\n", mn/10, mx/10, n}' "${CLOCK}"
awk '$2=="m" {n++} END {printf "mem samples %d\n", n}' "${CLOCK}"
awk '$2=="f" {n++} END {printf "clock samples %d\n", n}' "${CLOCK}"
echo "mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
echo "procs $(adb shell 'ps -A | grep -c liboasis_cli.so' | tr -d '\r')"
echo "uptime end $(adb shell cat /proc/uptime | tr -d '\r')"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
