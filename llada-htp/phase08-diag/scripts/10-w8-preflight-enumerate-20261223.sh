#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ROOT=/data/local/tmp/llada
ORIG=/data/local/tmp/llada/w8_screen_original_20261223.txt

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

"${ADB}" start-server
echo "adb_start_server_rc=$?"
echo "serial_arg=${SERIAL}"
"${ADB}" devices -l
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
model="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.product.model' | tr -d '\r')"
echo "board_serial=${board}"
echo "device_model=${model}"
if [ "${board}" != "324753221196" ]; then
    echo "FATAL: unexpected board serial ${board}" >&2
    exit 91
fi

echo "--- before wake screen/mem/models"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
"${ADB}" -s "${SERIAL}" shell "ls -lh ${ROOT}/models 2>/dev/null || true"
"${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/llada-token-probe ${ROOT}/bin/run-probe-device.sh ${ROOT}/lib/libllama.so ${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf"

orig_timeout="$("${ADB}" -s "${SERIAL}" shell 'settings get system screen_off_timeout' | tr -d '\r')"
orig_stay="$("${ADB}" -s "${SERIAL}" shell 'settings get global stay_on_while_plugged_in' | tr -d '\r')"
echo "original_screen_timeout=${orig_timeout}"
echo "original_stay_on=${orig_stay}"
if [ -z "${orig_timeout}" ] || [ -z "${orig_stay}" ]; then
    echo "FATAL: could not read current screen settings" >&2
    exit 92
fi
"${ADB}" -s "${SERIAL}" shell "mkdir -p ${ROOT}; printf 'screen_off_timeout=%s\nstay_on_while_plugged_in=%s\n' '${orig_timeout}' '${orig_stay}' > ${ORIG}"
echo "--- stored"
"${ADB}" -s "${SERIAL}" shell "cat ${ORIG}"

"${ADB}" -s "${SERIAL}" shell 'input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; svc power stayon true; settings put system screen_off_timeout 14400000'
sleep 1
echo "--- after wake screen/mem"
"${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness; settings get system screen_off_timeout; settings get global stay_on_while_plugged_in; grep MemAvailable /proc/meminfo'
state="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${state}"
if ! printf '%s\n' "${state}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: device is not Awake" >&2
    exit 90
fi

echo "--- selected environment (before adding per-run env)"
"${ADB}" -s "${SERIAL}" shell 'env | sort'

echo "--- B1 rootless clock/frequency node enumeration"
"${ADB}" -s "${SERIAL}" shell sh -s <<'ENUM_EOF'
echo "id=$(id)"
echo "kernel=$(uname -a)"
for d in /sys/class/devfreq /sys/class/thermal /sys/class/hwmon /sys/class/kgsl /sys/class/kgsl/kgsl-3d0 /sys/devices/platform/soc /sys/devices/system/cpu/cpu0/cpufreq /sys/kernel/debug /sys/kernel/debug/clk /sys/kernel/debug/clk/clk_summary; do
  echo "PATH ${d}"
  ls -ld "${d}" 2>&1
  echo "READABLE ${d} $([ -r "${d}" ] && echo yes || echo no)"
done
echo "--- devfreq entries"
ls -la /sys/class/devfreq 2>&1
for d in /sys/class/devfreq/*; do
  [ -e "${d}" ] || continue
  echo "DEV ${d}"
  for f in name available_frequencies available_governors governor cur_freq min_freq max_freq; do
    if [ -e "${d}/${f}" ]; then
      printf "%s: " "${f}"
      cat "${d}/${f}" 2>&1
      echo " cat_rc=$?"
    else
      echo "${f}: ABSENT"
    fi
  done
done
echo "--- thermal entries"
ls -la /sys/class/thermal 2>&1
for z in /sys/class/thermal/thermal_zone*; do
  [ -e "${z}" ] || continue
  t="$(cat ${z}/type 2>&1)"; trc=$?
  v="$(cat ${z}/temp 2>&1)"; vrc=$?
  echo "ZONE ${z} type=${t} type_rc=${trc} temp=${v} temp_rc=${vrc}"
done
for z in /sys/class/thermal/cooling_device*; do
  [ -e "${z}" ] || continue
  t="$(cat ${z}/type 2>&1)"; trc=$?
  v="$(cat ${z}/cur_state 2>&1)"; vrc=$?
  echo "COOLING ${z} type=${t} type_rc=${trc} cur_state=${v} state_rc=${vrc}"
done
echo "--- cpu cpufreq"
for d in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -e "${d}" ] || continue
  echo "CPUFREQ ${d}"
  for f in scaling_cur_freq scaling_min_freq scaling_max_freq scaling_available_frequencies; do
    [ -e "${d}/${f}" ] && { printf "%s: " "${f}"; cat "${d}/${f}" 2>&1; echo " cat_rc=$?"; }
  done
done
echo "--- /sys/devices/platform/soc entry names"
ls -1 /sys/devices/platform/soc 2>&1
echo "--- frequency-like readable nodes under soc (maxdepth 4)"
find /sys/devices/platform/soc -maxdepth 4 -type f -readable 2>/dev/null | grep -Ei 'freq|clock|vote|hmx|cdsp|hex|dram|llcc' | head -200
echo "--- unreadable candidate files"
for f in /sys/kernel/debug/clk/clk_summary /sys/kernel/debug/clk/hfpll_hmx_pm /sys/kernel/debug/clk/hfpll_hmx_cm /sys/kernel/debug/clk/hfpll_hmx_clk; do
  if [ -e "${f}" ]; then echo "EXISTS ${f} readable=$([ -r ${f} ] && echo yes || echo no)"; cat "${f}" 2>&1 | head -2; else echo "ABSENT ${f}"; fi
done
echo "--- global path names matching hmx/dram/cdsp under /sys (maxdepth 4)"
find /sys -maxdepth 4 \( -iname '*hmx*' -o -iname '*cdsp*' -o -iname '*dram*' \) 2>/dev/null | head -200
echo "ENUM_END"
ENUM_EOF
enum_rc=$?
echo "enum_rc=${enum_rc}"

echo "--- gate status after"
bash /d/npu-gate/gate.sh status
