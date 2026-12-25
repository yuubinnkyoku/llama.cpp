#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w84-maxis-20261226-run3
SCRIPTS=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts
PYTHON=D:/llada-w0/venv-hfref/Scripts/python.exe
ROOT=/data/local/tmp/llada
IQ4=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
MATH_PROMPT=/data/local/tmp/llada/prompts/math.txt
EMPTY_PROMPT=/data/local/tmp/llada/prompts/w84_empty.txt
DEV_SAMPLER=/data/local/tmp/llada/bin/w84_run_sampler.sh
DEV_PROBE=/data/local/tmp/llada/bin/w84_run_probe.sh
TOKEN_HASH_IQ4=dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a
WANT_IQ4=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
WANT_PROBE=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725

mkdir -p "${RESULT_DIR}"

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
"${ADB}" start-server
echo "SESSION_START_HOST=$(date -Is)"
echo "serial_arg=${SERIAL}"
echo "RESULT_DIR=${RESULT_DIR}"
"${ADB}" devices -l
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || { echo "FATAL: board serial mismatch"; exit 91; }
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake"; exit 90
fi

probe_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/llada-token-probe" | awk '{print $1}' | tr -d '\r')"
iq4_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${IQ4}" | awk '{print $1}' | tr -d '\r')"
echo "probe_sha=${probe_sha}"
echo "iq4_sha=${iq4_sha}"
[ "${probe_sha}" = "${WANT_PROBE}" ] || { echo "FATAL: probe sha mismatch"; exit 92; }
[ "${iq4_sha}" = "${WANT_IQ4}" ] || { echo "FATAL: IQ4_XS sha mismatch"; exit 93; }
"${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/run-probe-device.sh ${ROOT}/lib/libllama.so"
"${ADB}" -s "${SERIAL}" shell 'df -h /data/local/tmp; grep MemAvailable /proc/meminfo; swapfree_kb="$(awk '\''/^SwapFree:/{print $2}'\'' /proc/meminfo)"; echo swapfree_kb=${swapfree_kb}'

echo "--- prepare results and prompts"
"${ADB}" -s "${SERIAL}" shell "mkdir -p ${ROOT}/results ${ROOT}/prompts; : > ${EMPTY_PROMPT}; chmod 644 ${EMPTY_PROMPT}; wc -c ${EMPTY_PROMPT} ${MATH_PROMPT}; sha256sum ${MATH_PROMPT}"
if [ "$("${ADB}" -s "${SERIAL}" shell "wc -c < ${EMPTY_PROMPT}" | tr -d '\r ')" != "0" ]; then
    echo "FATAL: empty prompt file is not empty"; exit 94
fi

echo "--- session start battery"
"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w84_20261226_session_start_battery.txt"
cat "${RESULT_DIR}/w84_20261226_session_start_battery.txt"

echo "--- push W8.4 device scripts"
"${ADB}" push "${SCRIPTS}/71-w84-run-sampler-device.sh" "${DEV_SAMPLER}"
prc=$?; echo "sampler_push_rc=${prc}"; [ "${prc}" -eq 0 ] || exit 95
"${ADB}" push "${SCRIPTS}/72-w84-run-probe-device.sh" "${DEV_PROBE}"
prc=$?; echo "probe_push_rc=${prc}"; [ "${prc}" -eq 0 ] || exit 95
"${ADB}" -s "${SERIAL}" shell "chmod 644 ${DEV_SAMPLER} ${DEV_PROBE}; sha256sum ${DEV_SAMPLER} ${DEV_PROBE}"
echo "local_w84_scripts"; sha256sum "${SCRIPTS}/71-w84-run-sampler-device.sh" "${SCRIPTS}/72-w84-run-probe-device.sh"

run_snapshot_before() {
    tag="$1"
    echo "GATE_STATUS_RUN_BEGIN tag=${tag}"
    bash /d/npu-gate/gate.sh status
    echo "GATE_STATUS_RUN_END tag=${tag}"
}
run_snapshot_after() {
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

# mode=min uses the W8.4 variable-canvas wrapper and empty prompt.
# mode=anchor uses the existing W8.1 run-probe-device.sh with the exact
# math/block32/steps160/algorithm4/early-stop configuration.
run_sample() {
    local tag="$1" mode="$2" ub="$3" block="$4" steps="$5" alg="$6" skip="$7" promptfile="$8" exp_hash="$9" min_forward="${10}" verbose="${11:-0}"
    run_snapshot_before "${tag}"
    echo "=== ${tag} mode=${mode} ub=${ub} block=${block} steps=${steps} alg=${alg} skip=${skip} promptfile=${promptfile} verbose=${verbose}"
    if [ "${verbose}" = "1" ]; then
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "GGML_HEXAGON_VERBOSE=1 sh ${DEV_SAMPLER} ${tag} ${mode} ${IQ4} ${ub} ${block} ${steps} ${alg} ${skip} ${promptfile} --verbose"
    else
        timeout 1800s "${ADB}" -s "${SERIAL}" shell "sh ${DEV_SAMPLER} ${tag} ${mode} ${IQ4} ${ub} ${block} ${steps} ${alg} ${skip} ${promptfile}"
    fi
    rc=$?
    echo "sample_run_rc=${rc}"
    run_snapshot_after "${tag}"
    pull_artifact_set "${tag}"
    if [ "${rc}" -ne 0 ]; then echo "FATAL: sample run failed tag=${tag} rc=${rc}"; exit 99; fi
    local expect_ninput=8
    if [ "${mode}" = "anchor" ]; then expect_ninput=32; fi
    if [ -n "${exp_hash}" ]; then
        "${PYTHON}" "${SCRIPTS}/18_w84_run_stats.py" "${RESULT_DIR}/${tag}" --expect-hash "${exp_hash}" --expect-ninput "${expect_ninput}" --min-forward "${min_forward}"
        src=$?
    else
        "${PYTHON}" "${SCRIPTS}/18_w84_run_stats.py" "${RESULT_DIR}/${tag}" --expect-ninput "${expect_ninput}" --min-forward "${min_forward}"
        src=$?
    fi
    echo "stats_exit=${src}"
    if [ "${src}" -ne 0 ]; then echo "FATAL: stats or hash check failed tag=${tag} rc=${src}"; exit 100; fi
    echo "RUN_ORDER_TAG=${tag} mode=${mode} ub=${ub} block=${block} steps=${steps} alg=${alg} skip=${skip}"
    sleep 5
}

# 3 runs per point, ordered 16,32,64,160 repeatedly.
for cyc in 1 2 3; do
    run_sample "w84_20261226_m16_r${cyc}" min 16 8 32 0 high-noise "${EMPTY_PROMPT}" "" 16 0
    run_sample "w84_20261226_m32_r${cyc}" min 32 16 32 0 high-noise "${EMPTY_PROMPT}" "" 16 0
    run_sample "w84_20261226_m64_r${cyc}" min 64 32 32 0 high-noise "${EMPTY_PROMPT}" "" 16 0
    run_sample "w84_20261226_m160_r${cyc}" anchor 160 32 160 4 none "${MATH_PROMPT}" "${TOKEN_HASH_IQ4}" 96 0
done

# Task B: verbose-only kernel-class runs, one per M. Not used for speed.
for m in 16 32 64; do
    ub="$m"; blk=$((m / 2))
    run_sample "w84_20261226_verbose_m${m}" min "${ub}" "${blk}" 32 0 high-noise "${EMPTY_PROMPT}" "" 16 1
done
run_sample "w84_20261226_verbose_m160" anchor 160 32 160 4 none "${MATH_PROMPT}" "${TOKEN_HASH_IQ4}" 96 1

echo "SESSION_END_HOST=$(date -Is)"
"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w84_20261226_session_end_battery.txt"
echo "--- session end battery"
cat "${RESULT_DIR}/w84_20261226_session_end_battery.txt"
echo "--- final device memory/disk"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; df -h /data/local/tmp /tmp'
echo "=== final gate status"
bash /d/npu-gate/gate.sh status
