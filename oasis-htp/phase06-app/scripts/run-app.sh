#!/usr/bin/env bash
# W6 task B: run the eight frame Oasis rollout inside the Box app, on the NPU, through one gate
# call. The script deploys the APK and the weights, starts the Oasis screen over adb, waits for
# the run to finish, and records the clock, the memory and the frame hashes for the report.
#
# The app writes the CLI log and the frames to filesDir, and copies them to its external files
# directory on every UI tick, which is what this script reads. The frame hashes of the W5 task D
# f32 arm are the reference: same binary path, same inputs, same env, so the frames must match.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${OUT_DIR:-/d/tmp/oasis-w6}"
APK="${APK:-/d/tmp/oasis-w6/app-debug.apk}"
PKG=com.box.gallery.qwen4
EXT=/sdcard/Android/data/${PKG}/files
DEV=/data/local/tmp/oasis
ACT=${PKG}/com.box.gallery.oasis.OasisActivity
LIMIT_S="${LIMIT_S:-5400}"
FRAMES="${FRAMES:-8}"
STEPS="${STEPS:-100}"
BIN_MD5=91d6eb612feaa6add703667621f55cdd
SKEL_MD5=5604475ab10ad9385c0fa8098b3bf6d1
DIT_SHA=88cd510c342e5f550a70cfb5b75d5feea24c1eee03e77d7143cddf0aded4137e
VAE_SHA=cd94f87edb14d2f83df667c926fce946b5c5447831f839918c957450d903ac01
W5_FRAMES="200c66cd3d51a26ffa853d44ab2e0efa 61a20df96f6a6ca65938521c9721856a 99ce07f963a41ddb51b62931ec93938d 77a155c010718d93545bf600f1f6bb0c fa392a2079867d201b3424baf695f681 2307dd023ea26f9d0469a613615d7467 7c2bdf9a256de486688a6243b0164cc7 a42deaa7c6e7372bd0f345c174cbb04d"

mkdir -p "${OUT}"
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
echo "serial ${SERIAL} apk ${APK} limit ${LIMIT_S}s"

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
echo "df data $(adb shell df -h /data | tail -1 | tr -d '\r')"
bash /d/npu-gate/gate.sh status

# The project rule is 7 GB free before the weights load. The gate checks that before the script
# runs, but an aborted earlier run can leave its child holding 4 GB, and the owner's apps refill
# whatever we free, so the cleanup and the wait belong here, in this order.
echo "== free memory for the run"
adb shell "am force-stop ${PKG}" >/dev/null 2>&1
adb shell "pkill -f llama-oasis" >/dev/null 2>&1
avail=0
for i in $(seq 1 40); do
  avail=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
  echo "mem ${i} $(awk -v k="${avail}" 'BEGIN{printf "%.2f GB", k/1048576}')"
  if [ "${avail:-0}" -ge 7340032 ]; then break; fi
  if [ "${i}" = 6 ] || [ "${i}" = 12 ]; then adb shell "am kill-all" >/dev/null 2>&1; fi
  sleep 15
done
if [ "${avail:-0}" -lt 7340032 ]; then
  echo "MemAvailable did not reach 7 GB, the device is in use. Report and stop."
  bash /d/npu-gate/gate.sh status
  exit 6
fi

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

echo "== deploy weights into the app external dir"
adb shell "mkdir -p ${EXT}/oasis" >/dev/null 2>&1
probe=$(adb shell "echo ok > ${EXT}/oasis/.probe && cat ${EXT}/oasis/.probe" | tr -d '\r')
if [ "${probe}" != "ok" ]; then
  echo "shell cannot write the app dir, starting the app once to create it"
  adb shell "am start -n ${PKG}/com.box.gallery.MainActivity" >/dev/null 2>&1
  sleep 8
  adb shell "am force-stop ${PKG}" >/dev/null 2>&1
  adb shell "mkdir -p ${EXT}/oasis" >/dev/null 2>&1
  probe=$(adb shell "echo ok > ${EXT}/oasis/.probe && cat ${EXT}/oasis/.probe" | tr -d '\r')
  [ "${probe}" = "ok" ] || { echo "cannot write ${EXT}/oasis, abort"; exit 5; }
fi
adb shell "rm -f ${EXT}/oasis/.probe" >/dev/null 2>&1

for pair in "oasis-dit-f32.gguf:2431796992" "oasis-vae-f32.gguf:916999424"; do
  name=${pair%%:*}
  want=${pair##*:}
  have=$(adb shell "stat -c %s ${EXT}/oasis/${name} 2>/dev/null" | tr -d '\r')
  if [ "${have:-0}" = "${want}" ]; then
    echo "present ${name} ${have}"
    continue
  fi
  src=""
  for cand in "${DEV}/models/${name}" "${DEV}/${name}"; do
    if [ -n "$(adb shell "ls ${cand} 2>/dev/null" | tr -d '\r')" ]; then src="${cand}"; break; fi
  done
  if [ -n "${src}" ]; then
    echo "copy ${src} -> ${EXT}/oasis/${name}"
    adb shell "cp ${src} ${EXT}/oasis/${name}" || { echo "copy failed"; exit 5; }
  else
    local_src=/d/tmp/oasis-w2b/${name}
    echo "no device copy, pushing ${local_src}"
    adb push "$(win "${local_src}")" "${EXT}/oasis/${name}" >/dev/null || { echo "push failed"; exit 5; }
  fi
  have=$(adb shell "stat -c %s ${EXT}/oasis/${name}" | tr -d '\r')
  echo "deployed ${name} ${have} (want ${want})"
  [ "${have}" = "${want}" ] || { echo "size mismatch for ${name}"; exit 5; }
done
echo "== sha256 device"
adb shell "sha256sum ${EXT}/oasis/oasis-dit-f32.gguf ${EXT}/oasis/oasis-vae-f32.gguf" | tr -d '\r'
dit=$(adb shell "sha256sum ${EXT}/oasis/oasis-dit-f32.gguf" | tr -d '\r' | awk '{print $1}')
vae=$(adb shell "sha256sum ${EXT}/oasis/oasis-vae-f32.gguf" | tr -d '\r' | awk '{print $1}')
echo "dit ${dit} want ${DIT_SHA}"
echo "vae ${vae} want ${VAE_SHA}"
[ "${dit}" = "${DIT_SHA}" ] && [ "${vae}" = "${VAE_SHA}" ] || { echo "gguf sha256 mismatch, abort"; exit 5; }


# ---------------------------------------------------------------- run
CLOCK="${OUT}/app.clock.txt"
echo "== start ${ACT} at $(date +%H:%M:%S) mem $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
( while :; do
    ts=$(date +%H:%M:%S)
    f=$(adb shell 'for c in 0 4 6 7; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done' | tr -d '\r' | tr '\n' ' ')
    m=$(adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{print $2}')
    w=$(adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//')
    cli=$(adb shell "for p in \$(pidof liboasis_cli.so); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    app=$(adb shell "for p in \$(pidof ${PKG}); do grep -E 'VmRSS|VmSwap' /proc/\$p/status; done" 2>/dev/null | tr -d '\r' | awk '{printf "%s=%s ", $1, $2}')
    lg=$(adb shell "stat -c %s ${EXT}/oasis-out/oasis_native.log 2>/dev/null" | tr -d '\r')
    fr=$(adb shell "ls ${EXT}/oasis-out 2>/dev/null | grep -c '^frame_.*\\.bin$'" | tr -d '\r')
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
    [ "${w}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
    sleep 1
  done ) > "${CLOCK}" 2>&1 &
SAMP=$!

adb shell "am start -W -n ${ACT} --ei frames ${FRAMES} --ei steps ${STEPS} --ez autostart true" 2>&1 | tr -d '\r'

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
last_progress=""
while :; do
  sleep 10
  t=$((t + 10))
  tail=$(adb shell "tail -c 2000 ${EXT}/oasis-out/oasis_native.log 2>/dev/null" | tr -d '\r')
  prog=$(printf '%s\n' "${tail}" | grep -E '^progress ' | tail -1)
  if [ -n "${prog}" ]; then last_progress="${prog}"; fi
  done_line=$(printf '%s\n' "${tail}" | grep -E '^(PASS|FAIL):' | tail -1)
  frames=$(adb shell "ls ${EXT}/oasis-out 2>/dev/null | grep -c '^frame_.*\\.bin$'" | tr -d '\r')
  alive=$(adb shell "pidof liboasis_cli.so" | tr -d '\r')
  if [ "${t}" -ge "${last_report}" ]; then
    echo "t=${t}s frames=${frames:-0} cli=${alive:-none} progress: ${prog:-none}"
    last_report=$((last_report + 120))
  fi
  if [ "${shot1}" = 0 ] && [ "${t}" -ge 60 ]; then shot shot-1.png; shot1=1; fi
  if [ "${shot2}" = 0 ] && [ "${frames:-0}" -ge 2 ]; then shot shot-2.png; shot2=1; fi
  if [ -n "${done_line}" ]; then echo "run finished: ${done_line}"; break; fi
  if [ -z "${alive}" ] && [ "${t}" -gt 60 ]; then echo "cli process gone"; break; fi
  if [ "${t}" -ge "${LIMIT_S}" ]; then echo "limit reached"; break; fi
done

sleep 5
shot shot-end.png
kill "${SAMP}" 2>/dev/null
wait "${SAMP}" 2>/dev/null

# ---------------------------------------------------------------- verify
echo "== log tail"
adb shell "tail -n 30 ${EXT}/oasis-out/oasis_native.log" | tr -d '\r'
echo "== device frame md5"
adb shell "md5sum ${EXT}/oasis-out/frame_*.bin" | tr -d '\r' | sort -k2
got=$(adb shell "for f in 00 01 02 03 04 05 06 07; do md5sum ${EXT}/oasis-out/frame_f\$f.bin | cut -d' ' -f1; done" | tr -d '\r' | tr '\n' ' ')
echo "got  ${got}"
echo "want ${W5_FRAMES}"
if [ "$(echo "${got}" | sed 's/ *$//')" = "${W5_FRAMES}" ]; then
  echo "FRAMES MATCH the W5 task D f32 arm"
else
  echo "FRAMES DIFFER from the W5 task D f32 arm"
fi

rm -rf "${OUT}/app-frames"
mkdir -p "${OUT}/app-frames"
for f in $(adb shell "ls ${EXT}/oasis-out" | tr -d '\r'); do
  case "${f}" in
    frame_*) adb pull "${EXT}/oasis-out/${f}" "$(win "${OUT}/app-frames/${f}")" >/dev/null 2>&1
             echo "pull ${f} rc $? size $(stat -c %s "${OUT}/app-frames/${f}" 2>/dev/null || echo missing)" ;;
    oasis_native.log) adb pull "${EXT}/oasis-out/${f}" "$(win "${OUT}/app.log")" >/dev/null 2>&1 ;;
  esac
done
md5sum "${OUT}"/app-frames/*.bin 2>/dev/null

echo "== memory"
awk '$2=="m" {if ($3+0 < min || min==0) min=$3+0} END {printf "MemAvailable min %.2f GB\n", min/1048576}' "${CLOCK}"
awk '$2=="c" {for (i=3;i<=NF;i++) if ($i ~ /^VmSwap=/) {v=$i; sub("VmSwap=","",v); if (v+0>mx) mx=v+0}} END {printf "cli VmSwap max %d kB\n", mx}' "${CLOCK}"
echo "mem end $(adb shell grep MemAvailable /proc/meminfo | tr -d '\r' | tr -s ' ')"
echo "procs $(adb shell 'ps -A | grep -c liboasis_cli.so' | tr -d '\r')"
echo "uptime end $(adb shell cat /proc/uptime | tr -d '\r')"
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
