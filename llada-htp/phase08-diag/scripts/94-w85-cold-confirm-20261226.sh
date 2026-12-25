#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w85-mgran-20261226
SCRIPTS=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts
PYTHON=D:/llada-w0/venv-hfref/Scripts/python.exe
ROOT=/data/local/tmp/llada
IQ4=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
EMPTY_PROMPT=/data/local/tmp/llada/prompts/w84_empty.txt
DEV_SAMPLER=/data/local/tmp/llada/bin/w84_run_sampler.sh

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
[ "${board}" = "324753221196" ] || { echo "FATAL: board serial mismatch"; exit 91; }
echo "cold_confirmation_start=$(date -Is) board=${board}"

snapshot_before() {
    tag="$1"
    echo "GATE_STATUS_RUN_BEGIN tag=${tag}"
    bash /d/npu-gate/gate.sh status
    echo "GATE_STATUS_RUN_END tag=${tag}"
}

snapshot_after() {
    tag="$1"
    echo "GATE_STATUS_RUN_AFTER_BEGIN tag=${tag}"
    bash /d/npu-gate/gate.sh status
    echo "GATE_STATUS_RUN_AFTER_END tag=${tag}"
}

pull_artifact_set() {
    tag="$1"
    local suffix
    for suffix in json log metrics.txt; do
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}.${suffix}" "${RESULT_DIR}/${tag}.${suffix}" || true
    done
    for suffix in clock_mem.tsv clock_thermal.tsv clock_thermal_types.tsv probe_env.txt probe_cmdline.txt; do
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}_${suffix}" "${RESULT_DIR}/${tag}_${suffix}" || true
    done
}

wait_until_cool() {
    local label="$1"
    local target_c=40
    local start
    start="$(date +%s)"
    local cur=999999 elapsed=0 raw
    while :; do
        sleep 5
        raw="$("${ADB}" -s "${SERIAL}" shell 'for i in 32 33 34 35; do cat /sys/class/thermal/thermal_zone$i/temp; done' | tr -d '\r')"
        cur="$(printf '%s\n' "${raw}" | awk 'BEGIN {m = 0} $1 + 0 > m {m = $1 + 0} END {print m}')"
        elapsed=$(( $(date +%s) - start ))
        echo "COLD_WAIT label=${label} target_c=${target_c} current_max_c=$((cur / 1000)) waited_s=${elapsed}" | tee -a "${RESULT_DIR}/cold_wait.tsv"
        if [ "${cur}" -le $((target_c * 1000)) ]; then break; fi
        if [ "${elapsed}" -ge 300 ]; then echo "FATAL: cold wait timeout label=${label}"; exit 97; fi
    done
}

run_cold() {
    local tag="$1" ub="$2" block="$3" ctx="$4" batch="$5"
    snapshot_before "${tag}"
    echo "=== ${tag} cold-confirm ub=${ub} block=${block} steps=32 alg=0 skip=high-noise ctx=${ctx} batch=${batch}"
    timeout 1800s "${ADB}" -s "${SERIAL}" shell "CTX=${ctx} BATCH=${batch} sh ${DEV_SAMPLER} ${tag} min ${IQ4} ${ub} ${block} 32 0 high-noise ${EMPTY_PROMPT}"
    local rc=$?
    echo "sample_run_rc=${rc}"
    snapshot_after "${tag}"
    pull_artifact_set "${tag}"
    if [ "${rc}" -ne 0 ]; then echo "FATAL: sample run failed tag=${tag} rc=${rc}"; exit 99; fi
    "${PYTHON}" "${SCRIPTS}/18_w84_run_stats.py" "${RESULT_DIR}/${tag}" --expect-ninput 8 --min-forward 32
    local src=$?
    echo "stats_exit=${src}"
    if [ "${src}" -ne 0 ]; then echo "FATAL: stats failed tag=${tag}"; exit 100; fi
    echo "COLD_RUN_DONE tag=${tag} ub=${ub} block=${block} ctx=${ctx} batch=${batch}"
}

"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w85_20261226_cold_start_battery.txt"
cat "${RESULT_DIR}/w85_20261226_cold_start_battery.txt"

wait_until_cool before_m64
run_cold "w85_20261226_m64_cold" 64 32 192 160
wait_until_cool before_m128
run_cold "w85_20261226_m128_cold" 128 64 192 160
wait_until_cool before_m192
run_cold "w85_20261226_m192_cold" 192 96 256 192

echo "cold_confirmation_end=$(date -Is)"
"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w85_20261226_cold_end_battery.txt"
cat "${RESULT_DIR}/w85_20261226_cold_end_battery.txt"
echo "=== final gate status"
bash /d/npu-gate/gate.sh status
