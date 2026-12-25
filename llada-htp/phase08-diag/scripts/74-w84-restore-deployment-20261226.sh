#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ROOT=/data/local/tmp/llada
BUILD=D:/llada-w0/build-w1-android
MODEL_SRC=D:/llada-w0/out/w4_quants/iLLaDA-8B-Instruct-IQ4_XS-run1.gguf
PROMPT_SRC=D:/llada-w0/device/w2-prompts
RUNNER=D:/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase01-terminal/scripts/run-probe-device.sh

st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi
board="$("${ADB}" -s "${SERIAL}" shell 'getprop ro.serialno' | tr -d '\r')"
echo "board_serial=${board}"
[ "${board}" = "324753221196" ] || exit 91

echo "--- missing-state before restore"
"${ADB}" -s "${SERIAL}" shell "ls -ld ${ROOT} 2>&1; df -h /data/local/tmp; grep MemAvailable /proc/meminfo"
"${ADB}" -s "${SERIAL}" shell "mkdir -p ${ROOT}/bin ${ROOT}/lib ${ROOT}/prompts ${ROOT}/models ${ROOT}/results; echo mkdir_rc=\$?"

push_verified() {
    local remote="$1" local="$2" label="$3"
    local want actual
    want="$(sha256sum "${local}" | awk '{print $1}')"
    actual="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${remote} 2>/dev/null" | awk '{print $1}' | tr -d '\r')"
    if [ "${actual}" = "${want}" ]; then
        echo "SKIP ${label} sha_ok=${want} ${remote}"
        return 0
    fi
    echo "PUSH ${label} local=${local} bytes=$(stat -c %s "${local}") -> ${remote} want=${want}"
    "${ADB}" -s "${SERIAL}" push "${local}" "${remote}"
    local rc=$?
    echo "push_rc=${rc} ${label}"
    [ "${rc}" -eq 0 ] || return "${rc}"
    actual="$("${ADB}" -s "${SERIAL}" shell "sha256sum ${remote}" | awk '{print $1}' | tr -d '\r')"
    echo "check ${label} remote=${actual} want=${want}"
    [ "${actual}" = "${want}" ] || return 92
    return 0
}

# The W8.4-required stack, with hashes recorded by W7/W8.1 checks.
push_verified "${ROOT}/bin/llada-token-probe" "${BUILD}/llada-token-probe" "llada-token-probe" || exit 92
push_verified "${ROOT}/bin/run-probe-device.sh" "${RUNNER}" "run-probe-device.sh" || exit 92
push_verified "${ROOT}/bin/llama-diffusion-cli" "${BUILD}/bin/llama-diffusion-cli" "llama-diffusion-cli(not used by W8.4)" || exit 92
push_verified "${ROOT}/lib/libllama.so" "${BUILD}/bin/libllama.so" "libllama.so" || exit 92
push_verified "${ROOT}/lib/libllama-common.so" "${BUILD}/bin/libllama-common.so" "libllama-common.so" || exit 92
push_verified "${ROOT}/lib/libggml.so" "${BUILD}/bin/libggml.so" "libggml.so" || exit 92
push_verified "${ROOT}/lib/libggml-base.so" "${BUILD}/bin/libggml-base.so" "libggml-base.so" || exit 92
push_verified "${ROOT}/lib/libggml-cpu.so" "${BUILD}/bin/libggml-cpu.so" "libggml-cpu.so" || exit 92
push_verified "${ROOT}/lib/libggml-hexagon.so" "${BUILD}/bin/libggml-hexagon.so" "libggml-hexagon.so" || exit 92
push_verified "${ROOT}/lib/libggml-htp-v81.so" "${BUILD}/llama.cpp/ggml/src/ggml-hexagon/libggml-htp-v81.so" "libggml-htp-v81.so" || exit 92

for f in "${PROMPT_SRC}"/*.txt; do
    base="$(basename "${f}")"
    push_verified "${ROOT}/prompts/${base}" "${f}" "prompt:${base}" || exit 92
done

push_verified "${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf" "${MODEL_SRC}" "IQ4_XS model" || exit 92

"${ADB}" -s "${SERIAL}" shell "chmod 755 ${ROOT}/bin/llada-token-probe ${ROOT}/bin/run-probe-device.sh ${ROOT}/bin/llama-diffusion-cli; chmod 644 ${ROOT}/lib/*.so ${ROOT}/prompts/*.txt ${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf; echo chmod_rc=\$?"
echo "--- restored state"
"${ADB}" -s "${SERIAL}" shell "ls -l ${ROOT}/bin; ls -l ${ROOT}/lib; ls -l ${ROOT}/prompts | head -15; ls -lh ${ROOT}/models; df -h /data/local/tmp; grep MemAvailable /proc/meminfo"
"${ADB}" -s "${SERIAL}" shell "sha256sum ${ROOT}/bin/llada-token-probe ${ROOT}/bin/run-probe-device.sh ${ROOT}/lib/libllama.so ${ROOT}/lib/libllama-common.so ${ROOT}/models/iLLaDA-8B-Instruct-IQ4_XS.gguf"
echo "RESTORE_DONE"
