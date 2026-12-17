#!/usr/bin/env bash
# W10: the qf32 accumulator at production length. Two eight frame rollouts inside one gate hold.
# Both arms run the production env plus GGML_HEXAGON_MM_F32_QF32=1, so the pair shows the run to run
# spread and the frame hashes stand against the W7 shared table. The sampler runs on the device at
# 1 Hz, the host only pulls it at the end.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT=${OUT_DIR:-/d/tmp/oasis-w10}
BUILD=${BUILD_DIR:-/d/tmp/oasis-w8/build-android}
DEV=/data/local/tmp/oasis
SERIAL=${SERIAL:-100.108.106.81:5555}
FRAMES=${FRAMES:-8}
STEPS=${STEPS:-100}
PROD="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1 GGML_HEXAGON_MM_F32_QF32=1"
COOL_MAX=${COOL_MAX:-540}
COOL_GOAL=${COOL_GOAL:-400}   # 0.1 C units, the battery node

mkdir -p "${OUT}"
PROG="${OUT}/progress.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "${PROG}"; }

state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { say "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
md5h() { md5sum "$1" | awk '{print $1}'; }
mem() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | tr -s ' '; }
batt() { adb shell "dumpsys battery | grep -E 'level|temperature|status|AC powered|USB powered'" | tr -d '\r' | tr '\n' ' '; }
btemp() { adb shell "cat /sys/class/power_supply/battery/temp" | tr -d '\r'; }
wake_state() { adb shell "dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | sed 's/.*mWakefulness=//'; }

adb shell "dumpsys thermalservice" > "${OUT}/thermalservice-before.txt" 2>&1
adb shell "dumpsys activity exit-info" > "${OUT}/exit-info-before.txt" 2>&1
say "battery before $(batt)"
say "uptime $(adb shell 'cat /proc/uptime' | tr -d '\r')"
say "mem before $(mem)"

# ---- binary and skel ----
adb push "$(win "${BUILD}/bin/llama-oasis")" "${DEV}/llama-oasis" >/dev/null
adb push "$(win "${BUILD}/ggml/src/ggml-hexagon/htp-v81-prefix/src/htp-v81-build/libggml-htp-v81.so")" "${DEV}/libggml-htp-v81.so" >/dev/null
adb push "$(win "$(dirname "${BASH_SOURCE[0]}")/sampler.sh")" "${DEV}/sampler.sh" >/dev/null
adb shell "chmod 755 ${DEV}/llama-oasis ${DEV}/sampler.sh"
say "bin local $(md5h "${BUILD}/bin/llama-oasis") device $(adb shell "md5sum ${DEV}/llama-oasis" | tr -d '\r' | awk '{print $1}')"
say "skel local $(md5h "${BUILD}/ggml/src/ggml-hexagon/htp-v81-prefix/src/htp-v81-build/libggml-htp-v81.so") device $(adb shell "md5sum ${DEV}/libggml-htp-v81.so" | tr -d '\r' | awk '{print $1}')"
say "bin build time $(date -r "${BUILD}/bin/llama-oasis" +%Y-%m-%dT%H:%M:%S)"

for f in "${DEV}/models/oasis-dit-f32.gguf" "${DEV}/models/oasis-vae-f32.gguf" \
         "${DEV}/refs/f8/actions.bin" "${DEV}/refs/f8/latent_f00.bin"; do
  adb shell "test -f ${f}" || { say "missing ${f}"; exit 5; }
done
say "refs $(adb shell "ls ${DEV}/refs/steps100 | head -3" | tr -d '\r' | tr '\n' ' ')"

# ---- wait for the owner to stop using the phone ----
# The gate already waits for 7 GB. A run started under a foreground stream would be measured against
# a contended phone and can be stopped by the power policy, so wait for two sleeping samples first.
# The wait is capped: a target that never arrives must not stall the hold (W7.2 lesson).
idle_wait() {
  local t0=$(date +%s) st n=0
  while :; do
    st=$(wake_state)
    if [ "${st}" != "Awake" ]; then
      n=$((n + 1))
      if [ "${n}" -ge 2 ]; then say "owner idle (${st}), mem $(mem)"; return 0; fi
    else
      n=0
    fi
    if [ $(( $(date +%s) - t0 )) -ge "${IDLE_MAX}" ]; then
      say "idle wait capped at ${IDLE_MAX}s, screen ${st}, continue"; return 0
    fi
    sleep 20
  done
}
IDLE_MAX=${IDLE_MAX:-5400}
idle_wait

# ---- screen stays on ----
keep_awake() {
  adb shell "settings put system screen_off_timeout 2147483647" >/dev/null 2>&1
  adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
  adb shell "svc power stayon true" >/dev/null 2>&1
  adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
}
keep_awake
trap 'adb shell "svc power stayon false" >/dev/null 2>&1; adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1' EXIT
for i in $(seq 1 8); do
  st=$(wake_state); say "awake ${i} ${st}"
  [ "${st}" = "Awake" ] || { adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1; sleep 3; }
  sleep 2
done
[ "$(wake_state)" = "Awake" ] || { say "cannot keep the screen awake, abort"; exit 6; }

sampler_start() {  # $1 file
  adb shell "rm -f ${DEV}/stop.sample ${DEV}/sample.txt"
  adb shell "nohup sh ${DEV}/sampler.sh > ${DEV}/sample.txt 2>&1 &" >/dev/null 2>&1
  sleep 2
  say "sampler up $(adb shell 'pidof sh' | tr -d '\r' | wc -w) shells, first line $(adb shell 'head -1 /data/local/tmp/oasis/sample.txt' | tr -d '\r')"
}
sampler_stop() {  # $1 file
  adb shell "touch ${DEV}/stop.sample" >/dev/null 2>&1
  sleep 3
  adb pull "${DEV}/sample.txt" "$(win "$1")" >/dev/null 2>&1
  say "sampler lines $(wc -l < "$1") -> $1"
}

pull_frames() {  # $1 tag
  local tag=$1 d f
  rm -rf "${OUT}/frames-${tag}"; mkdir -p "${OUT}/frames-${tag}"
  say "hashes dev ${tag} $(adb shell "md5sum ${DEV}/out/${tag}/frames/*.bin 2>/dev/null" | tr -d '\r' | awk '{print $1}' | tr '\n' ' ')"
  for f in $(adb shell "ls ${DEV}/out/${tag}/frames" | tr -d '\r'); do
    d=$(adb pull "${DEV}/out/${tag}/frames/${f}" "$(win "${OUT}/frames-${tag}/${f}")" >/dev/null 2>&1; echo $?)
    say "pull ${f} rc ${d} size $(stat -c %s "${OUT}/frames-${tag}/${f}" 2>/dev/null || echo missing)"
  done
  say "hashes host ${tag} $(md5sum "${OUT}/frames-${tag}"/*.bin 2>/dev/null | awk '{print $1}' | tr '\n' ' ')"
}

run_arm() {  # $1 tag
  local tag=$1 rc
  adb shell "rm -rf ${DEV}/out/${tag}"
  say "== run ${tag} start frames ${FRAMES} steps ${STEPS}"
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=${DEV} ${PROD} timeout 3600 ./llama-oasis --model ${DEV}/models/oasis-dit-f32.gguf --vae ${DEV}/models/oasis-vae-f32.gguf --dit-parity ${DEV}/refs/f8 --rollout --frames ${FRAMES} --steps ${STEPS} --seed 1234 --rel 3e-4 --cos 0.999999 --frame-dir ${DEV}/out/${tag}/frames --frame-ref ${DEV}/refs/steps100" > "${OUT}/${tag}.log" 2>&1
  rc=$?
  say "== run ${tag} end rc ${rc} mem $(mem) batt $(btemp)"
  grep -E "^(window|frame|PASS|FAIL|oasis: (htp|activations))" "${OUT}/${tag}.log" >> "${PROG}"
  pull_frames "${tag}"
}

sampler_start "${OUT}/sample-a.txt"
run_arm w10a
sampler_stop "${OUT}/sample-a.txt"

# ---- cooldown, capped so an unreachable target cannot stall the hold ----
say "cooldown start batt $(btemp) skin $(adb shell 'cat /sys/class/thermal/thermal_zone63/temp' | tr -d '\r')"
for i in $(seq 1 $((COOL_MAX / 15))); do
  b=$(btemp)
  say "cool ${i} batt ${b}"
  [ "${b:-999}" -le "${COOL_GOAL}" ] && break
  sleep 15
done
say "cooldown end batt $(btemp) skin $(adb shell 'cat /sys/class/thermal/thermal_zone63/temp' | tr -d '\r')"
for i in 1 2 3 4; do
  st=$(wake_state); [ "${st}" = "Awake" ] || adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
  sleep 2
done
say "awake before b $(wake_state)"

sampler_start "${OUT}/sample-b.txt"
run_arm w10b
sampler_stop "${OUT}/sample-b.txt"

say "== procs $(adb shell 'ps -A | grep -c llama-oasis' | tr -d '\r')"
say "== mem end $(mem)"
say "== battery end $(batt)"
adb shell "dumpsys thermalservice" > "${OUT}/thermalservice-after.txt" 2>&1
adb shell "dumpsys activity exit-info" > "${OUT}/exit-info-after.txt" 2>&1
say "== uptime $(adb shell 'cat /proc/uptime' | tr -d '\r')"
bash /d/npu-gate/gate.sh status >> "${PROG}" 2>&1
say "== done"
