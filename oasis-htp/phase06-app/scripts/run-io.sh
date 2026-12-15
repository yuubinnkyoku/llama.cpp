#!/usr/bin/env bash
# W6 task B: stop whatever the app started, then measure whether the FUSE backed sdcard path is
# slow enough to explain a forward that takes 22 s instead of 1.7 s. Read only, no weights moved.
set -uo pipefail
export MSYS_NO_PATHCONV=1

PKG=com.box.gallery.qwen4
EXT=/sdcard/Android/data/${PKG}/files/oasis
TMP=/data/local/tmp/oasis/models

SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
if [ -z "${SERIAL:-}" ]; then echo "no device"; exit 4; fi
adb() { command adb -s "${SERIAL}" "$@"; }
mem_gb() { adb shell "grep MemAvailable /proc/meminfo" | tr -d '\r' | awk '{printf "%.2f", $2/1048576}'; }

echo "== before"
echo "cli procs $(adb shell 'pidof liboasis_cli.so' | tr -d '\r')"
echo "mem $(mem_gb) GB"
echo "== force stop the app"
adb shell "am force-stop ${PKG}" | tr -d '\r'
sleep 5
echo "cli procs after $(adb shell 'pidof liboasis_cli.so' | tr -d '\r')"
echo "app procs after $(adb shell \"pidof ${PKG}\" | tr -d '\r')"
echo "mem $(mem_gb) GB"

echo "== read 512 MB from the sdcard path"
adb shell "dd if=${EXT}/oasis-dit-f32.gguf of=/dev/null bs=1M count=512 2>&1 | tail -1" | tr -d '\r'
echo "== read 512 MB from the internal path"
adb shell "dd if=${TMP}/oasis-dit-f32.gguf of=/dev/null bs=1M count=512 2>&1 | tail -1" | tr -d '\r'
echo "== again, sdcard"
adb shell "dd if=${EXT}/oasis-dit-f32.gguf of=/dev/null bs=1M skip=512 count=512 2>&1 | tail -1" | tr -d '\r'
echo "== again, internal"
adb shell "dd if=${TMP}/oasis-dit-f32.gguf of=/dev/null bs=1M skip=512 count=512 2>&1 | tail -1" | tr -d '\r'
echo "== mounts"
adb shell "mount | grep -E ' /storage/emulated | /mnt/user ' " | tr -d '\r'

echo "== the forward times the run produced"
adb shell "grep -E '^progress f01' ${EXT}-out/oasis_native.log 2>/dev/null | head -3" | tr -d '\r'
echo "mem end $(mem_gb) GB"
bash /d/npu-gate/gate.sh status
echo "== done"
