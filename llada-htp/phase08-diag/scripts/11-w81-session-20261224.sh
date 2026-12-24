#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
RESULT_DIR=D:/llada-w0/device/w81-iq3s-20261224-run5
SCRIPTS=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/scripts
EVIDENCE=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase08-diag/evidence
PYTHON=D:/llada-w0/venv-hfref/Scripts/python.exe
ROOT=/data/local/tmp/llada
IQ4=/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
IQ3=/tmp/iLLaDA-8B-Instruct-IQ3_S.gguf
LOCAL_IQ3=D:/llada-w0/out/w81_quants/iLLaDA-8B-Instruct-IQ3_S-run1.gguf
SHA_IQ4=c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346
SHA_IQ3=acc5640f44a1b638b053b7809443a67dd8196c4e9295643981f4a2163066ab9d
SHA_PROBE=d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725
TOKEN_HASH_IQ4=dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a
IQ4_MODEL_BYTES=4294016512
IQ4_TENSOR_BYTES=4287758336
IQ3_MODEL_BYTES=3545333248
IQ3_TENSOR_BYTES=3539075072
VERIFY_TAG=w81_20261224_verify_iq3s
DEVSCRIPT=/data/local/tmp/llada/bin/w81_run_sampler.sh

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
[ "${probe_sha}" = "${SHA_PROBE}" ] || { echo "FATAL: probe sha mismatch"; exit 92; }
[ "${iq4_sha}" = "${SHA_IQ4}" ] || { echo "FATAL: IQ4_XS sha mismatch"; exit 93; }
"${ADB}" -s "${SERIAL}" shell 'df -h /data/local/tmp; ls -lh /data/local/tmp/llada/models'

# /data has only about 1.0 GB free; the 3.55 GB IQ3_S model must live in the
# 7.4 GB /tmp tmpfs for this session. Reclaim host memory as in W8 (the owner
# previously answered "自分で開けろ" to the same memory-pressure question).
echo "--- mem before am kill-all"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo'
"${ADB}" -s "${SERIAL}" shell 'am kill-all; echo am_kill_all_rc=$?'
sleep 2
echo "--- mem after am kill-all"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; df -h /tmp /data/local/tmp'

# Session start battery state.
"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w81_20261224_session_start_battery.txt"
echo "--- session start battery"
cat "${RESULT_DIR}/w81_20261224_session_start_battery.txt"

# Push the reusable per-run sampler inside this same gate measurement session.
"${ADB}" push "${SCRIPTS}/51-w81-run-sampler-device.sh" "${DEVSCRIPT}"
prc=$?
echo "device_sampler_push_rc=${prc}"
if [ "${prc}" -ne 0 ]; then echo "FATAL: sampler push failed"; exit 94; fi
"${ADB}" -s "${SERIAL}" shell "chmod 644 ${DEVSCRIPT}; sha256sum ${DEVSCRIPT}"

# Push IQ3_S model inside this same gate measurement session.
echo "--- push IQ3_S model"
"${ADB}" push "${LOCAL_IQ3}" "${IQ3}"
prc=$?
echo "iq3s_push_rc=${prc}"
if [ "${prc}" -ne 0 ]; then echo "FATAL: IQ3_S push failed"; exit 95; fi
dev_iq3_sha="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${IQ3}" | awk '{print $1}' | tr -d '\r')"
echo "iq3s_device_sha=${dev_iq3_sha}"
echo "iq3s_expected_sha=${SHA_IQ3}"
if [ "${dev_iq3_sha}" != "${SHA_IQ3}" ]; then echo "FATAL: IQ3_S device sha mismatch"; exit 96; fi
"${ADB}" -s "${SERIAL}" shell "ls -lh ${ROOT}/models"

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
    for suffix in clock_mem.tsv clock_thermal.tsv clock_thermal_types.tsv clock_cpu.tsv probe_env.txt probe_cmdline.txt; do
        "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${tag}_${suffix}" "${RESULT_DIR}/${tag}_${suffix}" || true
    done
}

# C2: validation run. We add GGML_SCHED_DEBUG=2 to GGML_HEXAGON_VERBOSE=1 to
# obtain both the HMX execute-op stream and the scheduler split assignment.
run_snapshot_before "${VERIFY_TAG}"
echo "=== ${VERIFY_TAG} validation: IQ3_S, GGML_HEXAGON_VERBOSE=1 GGML_SCHED_DEBUG=2 --verbose"
timeout 1800s "${ADB}" -s "${SERIAL}" shell "MODEL_PATH=${IQ3} CTX=192 GGML_SCHED_DEBUG=2 GGML_HEXAGON_VERBOSE=1 sh ${ROOT}/bin/run-probe-device.sh ${VERIFY_TAG} 33 160 160 math --diffusion-early-stop --verbose"
rc=$?
echo "verify_run_rc=${rc}"
for suffix in json log metrics.txt; do
    "${ADB}" -s "${SERIAL}" pull "${ROOT}/results/${VERIFY_TAG}.${suffix}" "${RESULT_DIR}/${VERIFY_TAG}.${suffix}" || true
done
run_snapshot_after "${VERIFY_TAG}"
if [ "${rc}" -ne 0 ]; then echo "FATAL: validation run failed rc=${rc}"; exit 97; fi

echo "=== validating IQ3_S HMX coverage"
"${PYTHON}" "${SCRIPTS}/09_w81_validate_iq3s.py" "${RESULT_DIR}/${VERIFY_TAG}" "${EVIDENCE}/w81-20261224-iq3s-validation.json"
vrc=$?
echo "iq3s_validation_exit=${vrc}"
if [ "${vrc}" -ne 0 ]; then echo "FATAL: IQ3_S HMX validation failed; stop before pair measurement"; exit 98; fi

run_sample() {
    tag="$1"
    model="$2"
    exp_hash="$3"
    mbytes="$4"
    tbytes="$5"
    run_snapshot_before "${tag}"
    echo "=== ${tag} model=${model} no-debug formal sample run"
    timeout 1800s "${ADB}" -s "${SERIAL}" shell "sh ${DEVSCRIPT} ${tag} ${model}"
    rc=$?
    echo "sample_run_rc=${rc}"
    run_snapshot_after "${tag}"
    pull_artifact_set "${tag}"
    if [ "${rc}" -ne 0 ]; then echo "FATAL: sample run failed tag=${tag} rc=${rc}"; exit 99; fi
    if [ -n "${exp_hash}" ]; then
        "${PYTHON}" "${SCRIPTS}/08_w81_run_stats.py" "${RESULT_DIR}/${tag}" --model-bytes "${mbytes}" --tensor-bytes "${tbytes}" --expect-hash "${exp_hash}"
        src=$?
    else
        "${PYTHON}" "${SCRIPTS}/08_w81_run_stats.py" "${RESULT_DIR}/${tag}" --model-bytes "${mbytes}" --tensor-bytes "${tbytes}"
        src=$?
    fi
    echo "stats_exit=${src}"
    if [ "${src}" -ne 0 ]; then echo "FATAL: stats or hash check failed tag=${tag} rc=${src}"; exit 100; fi
}

# C3: fixed alternating pair order: S -> X, X -> S.
PAIR_TAGS=(w81_20261224_pair1_iq3s w81_20261224_pair1_iq4xs w81_20261224_pair2_iq4xs w81_20261224_pair2_iq3s)
PAIR_MODELS=("${IQ3}" "${IQ4}" "${IQ4}" "${IQ3}")
PAIR_HASHES=("" "${TOKEN_HASH_IQ4}" "${TOKEN_HASH_IQ4}" "")
PAIR_MBYTES=("${IQ3_MODEL_BYTES}" "${IQ4_MODEL_BYTES}" "${IQ4_MODEL_BYTES}" "${IQ3_MODEL_BYTES}")
PAIR_TBYTES=("${IQ3_TENSOR_BYTES}" "${IQ4_TENSOR_BYTES}" "${IQ4_TENSOR_BYTES}" "${IQ3_TENSOR_BYTES}")
for idx in 0 1 2 3; do
    run_sample "${PAIR_TAGS[$idx]}" "${PAIR_MODELS[$idx]}" "${PAIR_HASHES[$idx]}" "${PAIR_MBYTES[$idx]}" "${PAIR_TBYTES[$idx]}"
done

# The pair comparison is complete, so IQ3_S is no longer needed. Delete its
# 3.55 GB tmpfs copy before the IQ4_XS heat soak. This removes the large
# memory-pressure/swap confound introduced by the storage workaround while
# preserving the device's thermal state and the prescribed order.
echo "--- remove IQ3_S tmpfs copy after pair comparison, before IQ4_XS heat soak"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; swapfree_kb="$(awk '\''/^SwapFree:/{print $2}'\'' /proc/meminfo)"; echo swapfree_before_rm_kb=${swapfree_kb}; rm -f /tmp/iLLaDA-8B-Instruct-IQ3_S.gguf; sync; echo tmp_rm_after_pair_rc=$?; df -h /tmp; grep MemAvailable /proc/meminfo; grep SwapFree /proc/meminfo'

# C4: heat soak is IQ4_XS only, with no cooling. Minimum 12, maximum 20.
soak_pfs=()
soak_n=0
for i in $(seq -w 1 20); do
    tag="w81_20261224_soak${i}_iq4xs"
    run_sample "${tag}" "${IQ4}" "${TOKEN_HASH_IQ4}" "${IQ4_MODEL_BYTES}" "${IQ4_TENSOR_BYTES}"
    pf="$("${PYTHON}" -c "import json; print(json.load(open(r'${RESULT_DIR}/${tag}.stats.json'))['per_forward_aggregate_ms'])")"
    soak_pfs+=("${pf}")
    soak_n=$((soak_n + 1))
    echo "SOAK_PROGRESS index=${soak_n} tag=${tag} per_forward_ms=${pf}"
    echo "${soak_n} ${tag} ${pf}" >> "${RESULT_DIR}/soak_progress.tsv"
    if [ "${soak_n}" -ge 12 ]; then
        check_json="$("${PYTHON}" "${SCRIPTS}/10_w81_soak_check.py" "${soak_pfs[$((soak_n-3))]}" "${soak_pfs[$((soak_n-2))]}" "${soak_pfs[$((soak_n-1))]}")"
        crc=$?
        printf 'SOAK_STOP_CHECK run=%s %s\n' "${soak_n}" "${check_json}" | tee -a "${RESULT_DIR}/soak_stop_checks.txt"
        if [ "${crc}" -eq 0 ]; then
            "${PYTHON}" -c "import json,sys; d=json.loads(sys.argv[1]); d['run']=int(sys.argv[2]); print(json.dumps(d))" "${check_json}" "${soak_n}" > "${RESULT_DIR}/soak_stop_decision.json"
            echo "SOAK_STOPPED_AT=${soak_n}"
            break
        fi
    fi
    if [ "${soak_n}" -eq 20 ]; then
        echo '{"stop":false,"run":20,"reason":"max_20_runs"}' > "${RESULT_DIR}/soak_stop_decision.json"
        echo "SOAK_REACHED_MAX20"
    fi
done

echo "SESSION_END_HOST=$(date -Is)"
"${ADB}" -s "${SERIAL}" shell 'dumpsys battery; echo "---power_supply---"; cat /sys/class/power_supply/battery/status 2>&1; echo "---temperature---"; cat /sys/class/power_supply/battery/temp 2>&1; echo "---capacity---"; cat /sys/class/power_supply/battery/capacity 2>&1' > "${RESULT_DIR}/w81_20261224_session_end_battery.txt"
echo "--- session end battery"
cat "${RESULT_DIR}/w81_20261224_session_end_battery.txt"
echo "SOAK_RUN_COUNT=${soak_n}"
echo "--- remove temporary /tmp IQ3_S model after measurements"
"${ADB}" -s "${SERIAL}" shell 'rm -f /tmp/iLLaDA-8B-Instruct-IQ3_S.gguf; echo tmp_rm_rc=$?; df -h /tmp; grep MemAvailable /proc/meminfo'
echo "--- memory and storage after /tmp cleanup"
"${ADB}" -s "${SERIAL}" shell 'grep MemAvailable /proc/meminfo; df -h /data/local/tmp'
echo "=== final gate status"
bash /d/npu-gate/gate.sh status
