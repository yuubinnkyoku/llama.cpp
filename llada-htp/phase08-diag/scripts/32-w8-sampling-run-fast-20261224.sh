#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w8-diag-20261223
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
EXPECTED_MODEL_SHA=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
EXPECTED_PROBE_SHA=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725
TAG=w8_20261224_diag_math_1s2

mkdir -p "${RESULT_DIR}"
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
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91
probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum /data/local/tmp/llada/bin/llada-token-probe" | awk '{print $1}' | tr -d '\r')"
model_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${MODEL}" | awk '{print $1}' | tr -d '\r')"
echo "probe_sha=${probe_sha}"
echo "model_sha=${model_sha}"
[ "${probe_sha}" = "${EXPECTED_PROBE_SHA}" ] || exit 92
[ "${model_sha}" = "${EXPECTED_MODEL_SHA}" ] || exit 93

echo "GATE_STATUS_RUN_BEGIN tag=${TAG}"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_RUN_END tag=${TAG}"

"${ADB}" -s "${SERIAL}" shell sh -s <<'DEV_EOF'
TAG=w8_20261224_diag_math_1s2
MODEL=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
ROOT=/data/local/tmp/llada
RES=${ROOT}/results/${TAG}
MEM=${RES}_clock_mem.tsv
TEMP=${RES}_clock_thermal.tsv
TYPES=${RES}_clock_thermal_types.tsv
FREQ=${RES}_clock_freq.tsv
CPU=${RES}_clock_cpu.tsv
ENVFILE=${RES}_probe_env.txt
CMDLINE=${RES}_probe_cmdline.txt
rm -f "${MEM}" "${TEMP}" "${TYPES}" "${FREQ}" "${CPU}" "${ENVFILE}" "${CMDLINE}"
echo "uptime_s mem_available_kb" > "${MEM}"
echo "uptime_s zone temp_raw" > "${TEMP}"
printf 'zone\ttype\n' > "${TYPES}"
echo "uptime_s path cur_freq" > "${FREQ}"
echo "uptime_s path cur_freq" > "${CPU}"
for z in /sys/class/thermal/thermal_zone*; do
    [ -e "${z}" ] || continue
    if read -r ztype < "${z}/type" 2>/dev/null; then :; else ztype=ERR; fi
    printf '%s\t%s\n' "${z##*/}" "${ztype}" >> "${TYPES}"
done
ls /sys/class/devfreq > "${RES}_clock_freq_ls.txt" 2>&1 || true

read -r start_up _ < /proc/uptime
echo "SAMPLER_START uptime_s=${start_up} id=$(id)"
echo "screen_before=$(dumpsys power 2>/dev/null | grep mWakefulness | tr -d '\r')"

echo "--- environment seen by run-probe wrapper"
env | sort | grep -E '^(GGML|LLADA|HTP|LD_|ADSP|PATH|HOME|USER|SHELL|ANDROID|PWD)' || true

MODEL_PATH="${MODEL}" CTX=192 sh "${ROOT}/bin/run-probe-device.sh" "${TAG}" 33 160 160 math --diffusion-early-stop &
runpid=$!
echo "RUN_WRAPPER_PID=${runpid}"

probe_pid=""
n=0
while kill -0 "${runpid}" 2>/dev/null; do
    read -r uptime _ < /proc/uptime
    memkb=""
    while read -r mk mv _; do
        if [ "${mk}" = "MemAvailable:" ]; then memkb="${mv}"; break; fi
    done < /proc/meminfo
    printf '%s\t%s\n' "${uptime}" "${memkb}" >> "${MEM}"
    for idx in 0 17 28 29 30 31 32 33 34 35 47 58 83; do
        z="/sys/class/thermal/thermal_zone${idx}/temp"
        if read -r ztemp < "${z}" 2>/dev/null; then :; else ztemp=ERR; fi
        printf '%s\tthermal_zone%s\t%s\n' "${uptime}" "${idx}" "${ztemp}" >> "${TEMP}"
    done
    for d in /sys/class/devfreq/*; do
        [ -e "${d}" ] || continue
        if read -r cf < "${d}/cur_freq" 2>/dev/null; then :; else cf=ERR; fi
        printf '%s\t%s\t%s\n' "${uptime}" "${d}" "${cf}" >> "${FREQ}"
    done
    for d in /sys/devices/system/cpu/cpufreq/policy*; do
        [ -e "${d}" ] || continue
        if read -r cf < "${d}/scaling_cur_freq" 2>/dev/null; then :; else cf=ERR; fi
        printf '%s\t%s\t%s\n' "${uptime}" "${d}" "${cf}" >> "${CPU}"
    done
    if [ -z "${probe_pid}" ]; then
        probe_pid="$(pidof llada-token-probe 2>/dev/null | awk '{print $1}')"
        if [ -n "${probe_pid}" ]; then
            tr '\0' '\n' < "/proc/${probe_pid}/environ" | sort > "${ENVFILE}"
            tr '\0' ' ' < "/proc/${probe_pid}/cmdline" > "${CMDLINE}"
            echo "PROBE_PID=${probe_pid}"
        fi
    fi
    n=$((n + 1))
    sleep 1
done
wait "${runpid}"
rc=$?
echo "SAMPLER_END n=${n} run_rc=${rc} probe_pid=${probe_pid}"
echo "screen_after=$(dumpsys power 2>/dev/null | grep mWakefulness | tr -d '\r')"
echo "mem_after=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
echo "--- clock files"
ls -l "${MEM}" "${TEMP}" "${TYPES}" "${FREQ}" "${CPU}" "${ENVFILE}" "${CMDLINE}" 2>&1
exit "${rc}"
DEV_EOF
rc=$?
echo "device_sampling_rc=${rc}"

for suffix in json log metrics.txt; do
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}.${suffix}" "${RESULT_DIR}/${TAG}.${suffix}" || true
done
for suffix in clock_mem.tsv clock_thermal.tsv clock_thermal_types.tsv clock_freq.tsv clock_cpu.tsv probe_env.txt probe_cmdline.txt clock_freq_ls.txt; do
    "${ADB}" -s "${SERIAL}" pull "/data/local/tmp/llada/results/${TAG}_${suffix}" "${RESULT_DIR}/${TAG}_${suffix}" || true
done

echo "GATE_STATUS_RUN_AFTER_BEGIN tag=${TAG}"
bash /d/npu-gate/gate.sh status
echo "GATE_STATUS_RUN_AFTER_END tag=${TAG}"
if [ "${rc}" -ne 0 ]; then
    echo "FATAL: ${TAG} returned rc=${rc}" >&2
    exit "${rc}"
fi
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
