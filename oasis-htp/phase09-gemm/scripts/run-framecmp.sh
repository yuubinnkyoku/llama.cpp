#!/usr/bin/env bash
# W9: compare the frames of the two pixel arms, and hash them. Two arms that differ only in the
# accumulator type should land on the same 8 bit frames; if they do, the pixel difference is zero and
# the numeric gate is met by a wide margin.
set -uo pipefail
export MSYS_NO_PATHCONV=1

OUT="${OUT_DIR:-/d/tmp/oasis-w9}"
DEV=/data/local/tmp/oasis
SERIAL="${SERIAL:-100.108.106.81:5555}"
state=$(command adb devices | awk -v s="${SERIAL}" '$1==s {print $2}')
[ "${state:-}" = "device" ] || { echo "no device at ${SERIAL}"; exit 4; }
adb() { command adb -s "${SERIAL}" "$@"; }
win() { cygpath -m "$1"; }
echo "serial ${SERIAL} at $(date +%H:%M:%S)"
bash /d/npu-gate/gate.sh status

echo "== files"
adb shell "ls -l ${DEV}/w9-frames-base ${DEV}/w9-frames-qf32" | tr -d '\r' | grep bin
echo "== md5 base"
adb shell "md5sum ${DEV}/w9-frames-base/*.bin" | tr -d '\r' | awk '{print $1, $2}'
echo "== md5 qf32"
adb shell "md5sum ${DEV}/w9-frames-qf32/*.bin" | tr -d '\r' | awk '{print $1, $2}'

for arm in base qf32; do
  mkdir -p "${OUT}/frames-${arm}"
  for n in 00 01 02; do
    adb pull "${DEV}/w9-frames-${arm}/frame_f${n}.bin" "$(win "${OUT}/frames-${arm}/frame_f${n}.bin")" >/dev/null 2>&1
  done
  echo "${arm} pulled $(ls "${OUT}/frames-${arm}" | wc -l) files"
done

python - <<'PY'
import struct, math, os
base = "/d/tmp/oasis-w9/frames-base"
qf32 = "/d/tmp/oasis-w9/frames-qf32"
def load(p):
    with open(p, "rb") as f:
        return f.read()
for n in ("00", "01", "02"):
    a = os.path.join(base, "frame_f%s.bin" % n)
    b = os.path.join(qf32, "frame_f%s.bin" % n)
    if not (os.path.exists(a) and os.path.exists(b)):
        print("f%s missing" % n); continue
    da, db = load(a), load(b)
    same = da == db
    cnt = min(len(da), len(db)) // 4
    va = struct.unpack("<%df" % cnt, da[:cnt * 4])
    vb = struct.unpack("<%df" % cnt, db[:cnt * 4])
    num = 0.0
    mx = 0.0
    for x, y in zip(va, vb):
        d = x - y
        num += d * d
        if abs(d) > mx:
            mx = abs(d)
    mse = num / cnt if cnt else 0.0
    psnr = 99.0 if mse == 0.0 else -10.0 * math.log10(mse)
    print("f%s bytes %d bit identical %s max_abs %.3e psnr %.2f dB" % (n, len(da), same, mx, psnr))
PY

bash /d/npu-gate/gate.sh status
echo "== done"
