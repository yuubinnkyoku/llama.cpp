#!/usr/bin/env bash
# W3 task B stage 1: deploy the HTP build, then LOAD_ONLY and one short forward with the
# matmul gate off and on, in one gate run.
set -uo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
OUT="${OUT_DIR:-/d/tmp/oasis-w3}"
DEV=/data/local/tmp/oasis
BUILD="${BUILD_DIR:-${ROOT_W}/build-w3-android}"
BIN="${BUILD}/bin/llama-oasis"
SKEL="${BUILD}/ggml/src/ggml-hexagon/libggml-htp-v81.so"

mkdir -p "${OUT}"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
echo "serial ${SERIAL}"

adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "settings put system screen_off_timeout 1800000" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
if adb shell "command -v timeout" 2>/dev/null | grep -q timeout; then
  TO="timeout 900"
else
  TO=""
fi
echo "timeout wrapper ${TO:-none}"
restore() {
  adb shell "svc power stayon false" >/dev/null 2>&1
  adb shell "settings put system screen_off_timeout 30000" >/dev/null 2>&1
}
trap restore EXIT

echo "screen $(adb shell dumpsys power | grep -m1 mWakefulness | tr -d '\r')"
echo "battery $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
echo "hostbin $(md5sum "${BIN}" | cut -d' ' -f1) $(stat -c%s "${BIN}") bytes"
echo "hostskel $(md5sum "${SKEL}" | cut -d' ' -f1) $(stat -c%s "${SKEL}") bytes"

adb shell "mkdir -p ${DEV}/htp"
adb push "${BIN}"  "${DEV}/htp/llama-oasis" >/dev/null 2>&1
adb push "${SKEL}" "${DEV}/htp/libggml-htp-v81.so" >/dev/null 2>&1
adb shell "chmod 755 ${DEV}/htp/llama-oasis"
H=$(md5sum "${BIN}" | cut -d' ' -f1)
D=$(adb shell "md5sum ${DEV}/htp/llama-oasis" | tr -d '\r' | cut -d' ' -f1)
echo "md5 bin host ${H} device ${D}"
[ "${H}" = "${D}" ] || { echo "md5 mismatch bin"; exit 5; }
H=$(md5sum "${SKEL}" | cut -d' ' -f1)
D=$(adb shell "md5sum ${DEV}/htp/libggml-htp-v81.so" | tr -d '\r' | cut -d' ' -f1)
echo "md5 skel host ${H} device ${D}"
[ "${H}" = "${D}" ] || { echo "md5 mismatch skel"; exit 5; }
echo "models $(adb shell "ls ${DEV}/models" | tr -d '\r' | tr '\n' ' ')"

mem() { adb shell "grep -E 'MemAvailable' /proc/meminfo" | tr -d '\r' | tr '\n' ' '; echo; }

# rpcmem has no entry in /proc/meminfo on this kernel, so probe the usual places
rpcmem() {
  adb shell "cat /proc/meminfo | grep -iE 'rpc|ion|dmabuf'; dumpsys meminfo -a 2>/dev/null | grep -iE 'rpc|ion|dmabuf' | head -5" | tr -d '\r' | tr '\n' '|'
  echo
}

state() {
  adb shell "settings get global low_power; dumpsys power | grep -m1 mWakefulness" | tr -d '\r' | tr '\n' ' '
  echo
}

run() {  # $1=tag $2=env $3=model $4..=args
  local tag=$1 envs=$2 model=$3; shift 3
  echo "== ${tag} : ${envs}"
  adb shell "cd ${DEV}/htp && ADSP_LIBRARY_PATH=${DEV}/htp OASIS_THREADS=8 ${envs} ${TO} ./llama-oasis --model ${model} $*" 2>&1 | tr -d '\r' > "${OUT}/b1-${tag}.log"
  local rc=${PIPESTATUS[0]}
  echo "== ${tag} rc ${rc}"
  grep -E "htp device|allocated buffer|op batching|tensors|PASS|FAIL|error|ggml-sched-split" "${OUT}/b1-${tag}.log" | head -20
}

echo "== state"
state
echo "== mem before"
mem
rpcmem
run load-f32-off  "GGML_OASIS_HTP_MM=0" "${DEV}/models/oasis-dit-f32.gguf" "--vae ${DEV}/models/oasis-vae-f32.gguf --load-only"
echo "== mem after f32 off"
mem
run load-f32-on   "GGML_OASIS_HTP_MM=1 GGML_HEXAGON_VERBOSE=1" "${DEV}/models/oasis-dit-f32.gguf" "--vae ${DEV}/models/oasis-vae-f32.gguf --load-only"
echo "== mem after f32 on"
mem
rpcmem
if ls "${OUT}/b1-load-f32-on.log" >/dev/null 2>&1 && grep -q "failed to allocate" "${OUT}/b1-load-f32-on.log"; then
  echo "== f32 weights do not fit, trying f16"
  run load-f16-on "GGML_OASIS_HTP_MM=1" "${DEV}/models/oasis-dit-f16.gguf" "--vae ${DEV}/models/oasis-vae-f32.gguf --load-only"
  echo "== mem after f16 on"
  mem
fi

run par-t02-off "GGML_OASIS_HTP_MM=0" "${DEV}/models/oasis-dit-f32.gguf" "--dit-parity ${DEV}/refs/ditref --cases T02 --rel 3e-4 --cos 0.999999"
run par-t02-on  "GGML_OASIS_HTP_MM=1 GGML_SCHED_SPLIT_TIMING=1 GGML_HEXAGON_PROFILE=1" "${DEV}/models/oasis-dit-f32.gguf" "--dit-parity ${DEV}/refs/ditref --cases T02 --rel 3e-4 --cos 0.999999"
echo "== mem after parity"
mem

echo "== procs"
adb shell "ps -A | grep -c llama-oasis" | tr -d '\r'
bash /d/npu-gate/gate.sh status
