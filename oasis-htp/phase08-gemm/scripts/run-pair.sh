#!/usr/bin/env bash
# W8: paired A/B of one forward at the eight frame window, alternating the two skel directories
# eight times. The wall clock of a rollout is too noisy while the owner uses the phone, so this
# keeps the sample short and compares medians of the same parity case.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w8}"
DEV=/data/local/tmp/oasis
BIN="${BIN:-/d/tmp/oasis-w8/build-android/bin/llama-oasis}"
SKEL_A="${SKEL_A:-${DEV}/htp-a}"
SKEL_B="${SKEL_B:-${DEV}/htp-b}"
LOCAL_A="${LOCAL_A:?local path of skel a}"
LOCAL_B="${LOCAL_B:?local path of skel b}"
PAIRS="${PAIRS:-8}"
BASE="OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1 GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1"

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
mkdir -p "${OUT}"
echo "serial ${SERIAL} pairs ${PAIRS} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status

adb shell "settings put global stay_on_while_plugged_in 7" >/dev/null 2>&1
adb shell "svc power stayon true" >/dev/null 2>&1
adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1

adb shell "mkdir -p ${SKEL_A} ${SKEL_B}"
adb push "$(win "${LOCAL_A}")" "${SKEL_A}/libggml-htp-v81.so" >/dev/null
adb push "$(win "${LOCAL_B}")" "${SKEL_B}/libggml-htp-v81.so" >/dev/null
adb push "$(win "${BIN}")" "${DEV}/llama-oasis-ab" >/dev/null
adb shell "chmod 755 ${DEV}/llama-oasis-ab"
echo "skel a $(adb shell "md5sum ${SKEL_A}/libggml-htp-v81.so" | tr -d '\r' | awk '{print $1}') local $(md5sum "${LOCAL_A}" | awk '{print $1}')"
echo "skel b $(adb shell "md5sum ${SKEL_B}/libggml-htp-v81.so" | tr -d '\r' | awk '{print $1}') local $(md5sum "${LOCAL_B}" | awk '{print $1}')"

run_one() {  # $1 skel dir
  adb shell -t "cd ${DEV} && ADSP_LIBRARY_PATH=$1 ${BASE} timeout 600 ./llama-oasis-ab --model ${DEV}/models/oasis-dit-f32.gguf --dit-parity ${DEV}/refs/ditref --rollout --frames 2 --steps 20 --seed 1234 --rel 3e-4 --cos 0.999999" 2>&1 | tr -d '\r'
}

LOG="${OUT}/pair.log"
: > "${LOG}"
for i in $(seq 1 "${PAIRS}"); do
  for arm in a b; do
    dir="${SKEL_A}"; [ "${arm}" = b ] && dir="${SKEL_B}"
    started=$(date +%s%N)
    out=$(run_one "${dir}")
    ended=$(date +%s%N)
    ms=$(( (ended - started) / 1000000 ))
    verdict=$(printf '%s\n' "${out}" | grep -E "^(PASS|FAIL)" | tail -1)
    maxabs=$(printf '%s\n' "${out}" | grep -E "final_layer" | tail -1 | awk '{print $2}')
    echo "${i} ${arm} ${ms} ${maxabs:-none} ${verdict:-none}" | tee -a "${LOG}"
  done
done

echo "== medians"
awk '{v[$2]=v[$2]" "$3} END {for (k in v) print k, v[k]}' "${LOG}"
for arm in a b; do
  awk -v a="${arm}" '$2==a {print $4}' "${LOG}" | sort -n | awk -v a="${arm}" '{x[NR]=$1} END {if (NR%2) m=x[(NR+1)/2]; else m=(x[NR/2]+x[NR/2+1])/2; printf "arm %s median %.1f ms over %d\n", a, m, NR}'
done
awk '$2=="a"{a=$3} $2=="b"{if (a>0) printf "pair %s ratio %.4f\n", $1, a/$3; a=0}' "${LOG}"
echo "== verdicts"
awk '{print $4, $5, $6}' "${LOG}" | sort | uniq -c
echo "battery end $(adb shell dumpsys battery | grep -E 'level|temperature' | tr -d '\r' | tr '\n' ' ')"
bash /d/npu-gate/gate.sh status
echo "== done"
