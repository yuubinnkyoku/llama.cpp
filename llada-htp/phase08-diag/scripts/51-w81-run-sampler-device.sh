#!/system/bin/sh
set -u

TAG="$1"
MODEL="$2"
ROOT=/data/local/tmp/llada
RES=${ROOT}/results/${TAG}
MEM=${RES}_clock_mem.tsv
TEMP=${RES}_clock_thermal.tsv
TYPES=${RES}_clock_thermal_types.tsv
CPU=${RES}_clock_cpu.tsv
ENVFILE=${RES}_probe_env.txt
CMDLINE=${RES}_probe_cmdline.txt

rm -f "${MEM}" "${TEMP}" "${TYPES}" "${CPU}" "${ENVFILE}" "${CMDLINE}"
printf 'uptime_s\tmem_available_kb\n' > "${MEM}"
printf 'uptime_s\tzone\ttemp_raw\n' > "${TEMP}"
printf 'zone\ttype\n' > "${TYPES}"
printf 'uptime_s\tpath\tcur_freq\n' > "${CPU}"
for z in /sys/class/thermal/thermal_zone*; do
    [ -e "${z}" ] || continue
    if read -r ztype < "${z}/type" 2>/dev/null; then :; else ztype=ERR; fi
    printf '%s\t%s\n' "${z##*/}" "${ztype}" >> "${TYPES}"
done

read -r start_up _ < /proc/uptime
echo "SAMPLER_START tag=${TAG} uptime_s=${start_up} model=${MODEL} id=$(id)"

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
echo "SAMPLER_END tag=${TAG} n=${n} run_rc=${rc} probe_pid=${probe_pid}"
exit "${rc}"
