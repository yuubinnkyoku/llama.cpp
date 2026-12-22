#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
NAME="${1:?name is required}"
EXPECT="${2:?expected hash is required}"
OUTBASE=D:/llada-w0/device/w6-results-20261222
REMOTE_OUT=/sdcard/Android/data/com.box.gallery.qwen4/files/llada-out
mkdir -p "${OUTBASE}"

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
echo "wake=$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
focus="$("${ADB}" -s "${SERIAL}" shell 'dumpsys window | grep mCurrentFocus' | tr -d '\r')"
echo "focus=${focus}"
if ! printf '%s\n' "${focus}" | grep -q 'com.box.gallery.qwen4'; then
    echo "FATAL: Box is not the foreground app" >&2
    exit 93
fi
echo "--- clear old mirror result files"
"${ADB}" -s "${SERIAL}" shell "rm -rf ${REMOTE_OUT}"
sleep 1

echo "--- send tap 1083,1543"
t0="$(date +%s%3N)"
"${ADB}" -s "${SERIAL}" shell 'input tap 1083 1543'
echo "send_tap_rc=$?"
sleep 2
echo "--- progress UI dump at +2s"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_progress.xml >/dev/null 2>&1; cat /sdcard/w6_progress.xml' \
    > "${OUTBASE}/w6_${NAME}_progress_ui.xml"
echo "progress_dump_bytes=$(wc -c < "${OUTBASE}/w6_${NAME}_progress_ui.xml")"

echo "--- wait for summary (up to 180s)"
deadline=$((SECONDS + 180))
found=0
while [ "${SECONDS}" -lt "${deadline}" ]; do
    if "${ADB}" -s "${SERIAL}" shell "test -f ${REMOTE_OUT}/last_result_summary.txt" >/dev/null 2>&1; then
        found=1
        break
    fi
    sleep 1
done
t1="$(date +%s%3N)"
echo "summary_found=${found}"
echo "LOCAL_WALL_MS=$((t1 - t0))"
if [ "${found}" -ne 1 ]; then
    echo "FATAL: result summary did not appear" >&2
    "${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_timeout.xml >/dev/null 2>&1; cat /sdcard/w6_timeout.xml'
    exit 91
fi
sleep 1
echo "--- pull result files"
"${ADB}" -s "${SERIAL}" pull "${REMOTE_OUT}/last_result_summary.txt" "${OUTBASE}/w6_${NAME}_last_result_summary.txt"
"${ADB}" -s "${SERIAL}" pull "${REMOTE_OUT}/last_result.json" "${OUTBASE}/w6_${NAME}_last_result.json"
"${ADB}" -s "${SERIAL}" pull "${REMOTE_OUT}/llada_native.log" "${OUTBASE}/w6_${NAME}_llada_native.log"
echo "--- result summary"
cat "${OUTBASE}/w6_${NAME}_last_result_summary.txt"
got="$(sed -n 's/^token_hash=//p' "${OUTBASE}/w6_${NAME}_last_result_summary.txt" | tr -d '\r')"
echo "got_hash=${got}"
echo "expected_hash=${EXPECT}"
if [ "${got}" != "${EXPECT}" ]; then
    echo "HASH_MATCH=FAIL" >&2
else
    echo "HASH_MATCH=PASS"
fi
echo "--- final UI dump"
"${ADB}" -s "${SERIAL}" shell 'uiautomator dump /sdcard/w6_final.xml >/dev/null 2>&1; cat /sdcard/w6_final.xml' \
    > "${OUTBASE}/w6_${NAME}_final_ui.xml"
echo "final_dump_bytes=$(wc -c < "${OUTBASE}/w6_${NAME}_final_ui.xml")"
echo "--- key log lines"
grep -aE 'total time:|diffusion early stop|probe.*wrote' "${OUTBASE}/w6_${NAME}_llada_native.log" | tail -8
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
[ "${got}" = "${EXPECT}" ]
