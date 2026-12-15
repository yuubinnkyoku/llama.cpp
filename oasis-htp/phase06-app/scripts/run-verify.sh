#!/usr/bin/env bash
# W6 task B: read the frames the CLI wrote into filesDir. The app also copies them to the external
# dir for adb, but that copy skips a file whose size did not change, so frame f01 there is the one
# the two step smoke run left behind. filesDir is the output the run itself produced.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w6}"
PKG=com.box.gallery.qwen4
SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
[ -n "${SERIAL:-}" ] || { echo "no device"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }

echo "== files in filesDir"
adb shell "run-as ${PKG} ls -l files/oasis/frames" | tr -d '\r'
echo "== md5 of the run output"
adb shell "run-as ${PKG} md5sum files/oasis/frames/frame_f00.bin files/oasis/frames/frame_f01.bin files/oasis/frames/frame_f02.bin files/oasis/frames/frame_f03.bin files/oasis/frames/frame_f04.bin files/oasis/frames/frame_f05.bin files/oasis/frames/frame_f06.bin files/oasis/frames/frame_f07.bin" | tr -d '\r'
echo "== mtime of the frames"
adb shell "run-as ${PKG} stat -c '%n %y' files/oasis/frames/frame_f01.bin" | tr -d '\r'
echo "== mirror copy for comparison"
adb shell "md5sum ${OUT_MIRROR:-/sdcard/Android/data/${PKG}/files/oasis-out/frame_f01.bin}" | tr -d '\r'

echo "== pull the frames"
rm -rf "${OUT}/filesdir-frames"
mkdir -p "${OUT}/filesdir-frames"
for f in 00 01 02 03 04 05 06 07; do
  adb exec-out "run-as ${PKG} cat files/oasis/frames/frame_f${f}.bin" > "${OUT}/filesdir-frames/frame_f${f}.bin" 2>/dev/null
  echo "frame_f${f}.bin $(stat -c %s "${OUT}/filesdir-frames/frame_f${f}.bin") $(md5sum "${OUT}/filesdir-frames/frame_f${f}.bin" | awk '{print $1}')"
done
echo "== pull the log"
adb exec-out "run-as ${PKG} cat files/oasis_native.log" > "${OUT}/filesdir-native.log" 2>/dev/null
echo "log $(stat -c %s "${OUT}/filesdir-native.log") bytes"
tail -5 "${OUT}/filesdir-native.log" | tr -d '\r'

echo "== compare with the W5 task D f32 arm"
W5="200c66cd3d51a26ffa853d44ab2e0efa 61a20df96f6a6ca65938521c9721856a 99ce07f963a41ddb51b62931ec93938d 77a155c010718d93545bf600f1f6bb0c fa392a2079867d201b3424baf695f681 2307dd023ea26f9d0469a613615d7467 7c2bdf9a256de486688a6243b0164cc7 a42deaa7c6e7372bd0f345c174cbb04d"
got=$(for f in "${OUT}"/filesdir-frames/frame_f*.bin; do md5sum "$f" | awk '{print $1}'; done | tr '\n' ' ' | sed 's/ *$//')
echo "got  ${got}"
echo "want ${W5}"
if [ "${got}" = "${W5}" ]; then
  echo "FRAMES MATCH the W5 task D f32 arm, all eight"
else
  echo "FRAMES DIFFER from the W5 task D f32 arm"
fi
bash /d/npu-gate/gate.sh status
echo "== done"
