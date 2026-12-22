#!/usr/bin/env bash
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
ID="${1:?prompt id is required}"
RESULT_DIR=D:/llada-w0/device/w6-results-20261222
PKG=com.box.gallery.qwen4
ACT=com.box.gallery.llada.LladaActivity
MIRROR=/sdcard/Android/data/${PKG}/files/llada-out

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
echo "adb_start_server_rc=$?"
awake="$("${ADB}" -s "${SERIAL}" shell 'dumpsys power | grep mWakefulness' | tr -d '\r')"
echo "wakefulness=${awake}"
if ! printf '%s\n' "${awake}" | grep -q 'mWakefulness=Awake'; then
    echo "FATAL: screen is not Awake" >&2
    exit 90
fi
echo "current_user=$("${ADB}" -s "${SERIAL}" shell am get-current-user | tr -d '\r')"
echo "prompt_id=${ID}"

"${ADB}" -s "${SERIAL}" shell "rm -rf ${MIRROR}"
"${ADB}" -s "${SERIAL}" shell "am force-stop ${PKG}"
sleep 1
before_up="$("${ADB}" -s "${SERIAL}" shell 'cut -d" " -f1 /proc/uptime' | tr -d '\r')"
echo "uptime_start=${before_up}"
echo "--- am start"
"${ADB}" -s "${SERIAL}" shell "am start -W --user 0 -n ${PKG}/${ACT} --es promptId ${ID} --ez autostart true"
echo "am_start_rc=$?"

found=0
for i in $(seq 1 600); do
    s="$("${ADB}" -s "${SERIAL}" shell "if [ -s ${MIRROR}/last_result_summary.txt ]; then echo yes; fi" 2>/dev/null | tr -d '\r')"
    if [ "${s}" = "yes" ]; then
        found=1
        echo "result_summary_seen_iter=${i}"
        break
    fi
    sleep 1
done
after_up="$("${ADB}" -s "${SERIAL}" shell 'cut -d" " -f1 /proc/uptime' | tr -d '\r')"
echo "uptime_end=${after_up}"
echo "result_found=${found}"

for suffix in llada_native.log last_result.json last_result_summary.txt; do
    "${ADB}" -s "${SERIAL}" pull "${MIRROR}/${suffix}" "${RESULT_DIR}/w6_llada_activity_${ID}_${suffix}" 2>&1 || true
done

if [ "${found}" -ne 1 ]; then
    echo "FAIL: no app result summary within 600s"
    echo "--- visible native log tail"
    "${ADB}" -s "${SERIAL}" shell "tail -30 ${MIRROR}/llada_native.log 2>/dev/null || true"
    "${ADB}" -s "${SERIAL}" shell "am force-stop ${PKG}" || true
    exit 93
fi

echo "--- app summary"
cat "${RESULT_DIR}/w6_llada_activity_${ID}_last_result_summary.txt"
got_hash="$(sed -n 's/^token_hash=//p' "${RESULT_DIR}/w6_llada_activity_${ID}_last_result_summary.txt")"
got_forward="$(sed -n 's/^n_forward=//p' "${RESULT_DIR}/w6_llada_activity_${ID}_last_result_summary.txt")"
case "${ID}" in
    math) want_hash=dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a; want_forward=96 ;;
    chat) want_hash=9fc36896fabf3928ab3c25554d60e2531f278d5058181091a76514639dabce4c; want_forward=96 ;;
    knowledge1) want_hash=68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f; want_forward=64 ;;
    *) echo "unsupported acceptance prompt ${ID}" >&2; exit 2 ;;
esac
echo "app_token_hash=${got_hash}"
echo "cli_reference_hash=${want_hash}"
echo "app_forward=${got_forward}"
echo "cli_reference_forward=${want_forward}"
if [ "${got_hash}" != "${want_hash}" ] || [ "${got_forward}" != "${want_forward}" ]; then
    echo "FAIL: app token hash/forward differs from W4.1 CLI reference" >&2
    exit 94
fi
echo "APP_HASH_MATCH=PASS"

"${ADB}" -s "${SERIAL}" shell "am force-stop ${PKG}"
echo "app_force_stopped=$?"
echo "--- gate status after"
bash /d/npu-gate/gate.sh status
