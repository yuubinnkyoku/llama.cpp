#!/usr/bin/env bash
# One measurement: cool down, run the command on the device under the sampler, pull the
# logs. Call it once per gate run.
# usage: measure.sh <name> <device command...>
set -uo pipefail

NAME=${1:?usage: measure.sh <name> <device command...>}
shift

# The phone shows up twice when USB and wifi are both up, and a bare adb call then fails.
# Resolve one serial here, inside the gate hold, and pin it for every call.
pick_serial() {
    if [ -n "${OASIS_ADB_SERIAL:-}" ] && adb devices | grep -q "^${OASIS_ADB_SERIAL}[[:space:]]*device"; then
        echo "${OASIS_ADB_SERIAL}"
        return
    fi
    adb devices | awk 'NR > 1 && $2 == "device" { print $1; exit }'
}
export ANDROID_SERIAL="$(pick_serial)"
echo "serial ${ANDROID_SERIAL}"
if [ -z "${ANDROID_SERIAL}" ]; then
    echo "no device"
    exit 4
fi
DEV=/data/local/tmp/oasis
OUTLOCAL="${OUTLOCAL:-/d/tmp/oasis-w2/runs}"
COOL="${COOL:-60}"
OUTLOCAL_W="$(cygpath -m "${OUTLOCAL}")"

mkdir -p "${OUTLOCAL}/${NAME}/"

# The repo checks out with CRLF, and /system/bin/sh chokes on it. Push an LF copy.
SRC="$(dirname "${BASH_SOURCE[0]}")/device-run.sh"
sed 's/$//' "${SRC}" > "${TMPDIR:-/tmp}/oasis-device-run.sh"
adb push "$(cygpath -m "${TMPDIR:-/tmp}/oasis-device-run.sh")" "${DEV}/bin/device-run.sh" >/dev/null
adb shell "chmod 755 ${DEV}/bin/device-run.sh"

if [ -n "${VERIFY_BIN:-}" ]; then
    lmd5=$(md5sum "${VERIFY_BIN}" | cut -d' ' -f1)
    dmd5=$(adb shell "md5sum ${DEV}/bin/llama-oasis" | tr -d '' | cut -d' ' -f1)
    echo "binary md5 local ${lmd5} device ${dmd5}"
    adb shell "chmod 755 ${DEV}/bin/llama-oasis"
    if [ "${lmd5}" != "${dmd5}" ]; then
        echo "binary md5 MISMATCH"
        exit 3
    fi
fi

# With the screen off the governor parks the cores near 0.8 GHz and a forward runs 15x
# slower. Keep the screen on for the measurement window and restore the setting after.
# With the screen off the governor caps the clusters at 384 MHz and 768 MHz, and a forward
# runs about 15x slower. Wake after the cool down, not before, or the screen sleeps again.
wake_state() {
    adb shell dumpsys power 2>/dev/null | tr -d '' | grep -o "mWakefulness=[A-Za-z]*" | head -1 | cut -d= -f2
}
wake_device() {
    adb shell "svc power stayon usb" >/dev/null 2>&1
    for _ in 1 2 3 4 5; do
        [ "$(wake_state)" = "Awake" ] && return 0
        adb shell "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
        sleep 1
    done
    return 1
}

# The OEM display timeout wins over stayon, so lift it for the window and restore it after.
SCREEN_TIMEOUT_ORIG=""
lift_screen_timeout() {
    SCREEN_TIMEOUT_ORIG=$(adb shell settings get system screen_off_timeout 2>/dev/null | tr -d '')
    adb shell settings put system screen_off_timeout 1800000 >/dev/null 2>&1
}
restore_screen_timeout() {
    if [ -n "${SCREEN_TIMEOUT_ORIG}" ] && [ "${SCREEN_TIMEOUT_ORIG}" != "null" ]; then
        adb shell settings put system screen_off_timeout "${SCREEN_TIMEOUT_ORIG}" >/dev/null 2>&1
    fi
}
trap restore_screen_timeout EXIT

echo "== cool down ${COOL}s =="
sleep "${COOL}"

echo "== battery and temp before =="
adb shell dumpsys battery 2>/dev/null | tr -d '\r' | grep -E "level|temperature"
for z in /sys/class/thermal/thermal_zone0/temp /sys/class/thermal/thermal_zone1/temp; do
    adb shell "cat $z" 2>/dev/null | tr -d '\r'
done
adb shell "cat /proc/meminfo" | tr -d '\r' | grep -E "MemAvailable|SwapFree"

if [ "${WAKE:-1}" = "1" ]; then
    lift_screen_timeout
    if wake_device; then
        echo "wake awake"
    else
        echo "wake FAILED, running in the parked state"
    fi
fi

echo "== run =="
adb shell "rm -rf ${DEV}/out/${NAME}; mkdir -p ${DEV}/out/${NAME}"
START=$(date +%s)
adb shell "sh ${DEV}/bin/device-run.sh ${DEV}/out/${NAME} $*"
END=$(date +%s)
RC=$(adb shell "cat ${DEV}/out/${NAME}/rc" 2>/dev/null | tr -d '')
RC=${RC:-255}
echo "wall $((END - START)) s, exit ${RC}"

# The wifi transport drops now and then. Reconnect once before giving up on the logs.
pull() {
    adb pull "$1" "$2" >/dev/null 2>&1 && return 0
    adb reconnect >/dev/null 2>&1
    adb wait-for-device
    sleep 2
    adb pull "$1" "$2" >/dev/null 2>&1
}
pull "${DEV}/out/${NAME}/run.log" "${OUTLOCAL_W}/${NAME}/"
pull "${DEV}/out/${NAME}/mem.log" "${OUTLOCAL_W}/${NAME}/"
pull "${DEV}/out/${NAME}/proc.log" "${OUTLOCAL_W}/${NAME}/"
pull "${DEV}/out/${NAME}/rc" "${OUTLOCAL_W}/${NAME}/"
adb shell "ls -l ${DEV}/out/${NAME}" | tr -d '\r'

if [ "${WAKE:-1}" = "1" ]; then
    restore_screen_timeout
    adb shell "svc power stayon false" >/dev/null 2>&1
fi

if [ -n "${POST_CMD:-}" ]; then
    echo "== post =="
    adb shell "${POST_CMD}"
fi

echo "== battery and temp after =="
adb shell dumpsys battery 2>/dev/null | tr -d '\r' | grep -E "level|temperature"

echo "== console =="
cat "${OUTLOCAL}/${NAME}/run.log" 2>/dev/null
echo "== memory (first, peak, last) =="
awk 'NR==1{f=$2} {l=$2; if ($2<min||NR==1) min=$2; if ($2>max) max=$2; n++}
     END{printf "MemAvailable kB first %d min %d last %d samples %d\n", f, min, l, n}' \
    "${OUTLOCAL}/${NAME}/mem.log" 2>/dev/null
echo "== process RSS (last sample) =="
tail -1 "${OUTLOCAL}/${NAME}/proc.log" 2>/dev/null
echo "== swap peak kB (process) =="
sed 's/.*VmSwap: *\([0-9]*\) kB.*/\1/' "${OUTLOCAL}/${NAME}/proc.log" 2>/dev/null | sort -n | tail -1
echo "== gate status =="
bash /d/npu-gate/gate.sh status
exit "${RC}"
