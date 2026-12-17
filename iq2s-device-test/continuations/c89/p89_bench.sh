#!/usr/bin/env bash
# Phase 89 goal 2: Loyal 6GB TQ1_0 on the device.
#   L1  llama-cli, 1 token prompt: model load time and TQ1_0 repack time apart
#   a1..a3  llama-bench, one rep each, separate processes (robin), median
#   b       llama-bench, three reps in one process
#   e1      short llama-cli run with GGML_HEXAGON_PROFILE=1 (splits, per op profile)
# Wrap with: bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_bench.sh
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs/bench
NGL=${NGL:-44}
mkdir -p "$OUT"

adb connect "$SERIAL" >/dev/null 2>&1
for _ in $(seq 1 20); do
    [ "$(adb devices | awk -v s="$SERIAL" '$1==s{print $2}')" = "device" ] && break
    sleep 2
done
SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
[ -n "${SER:-}" ] || { echo "P89R NO_DEVICE"; exit 3; }
export ANDROID_SERIAL="$SER"

for f in p89_bench1.sh p89_load.sh p89_evid.sh p89_cleanup.sh; do
    adb push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
    adb shell "chmod 755 $D/$f"
done

echo "=== cleanup before the runs ==="
adb shell "sh $D/p89_cleanup.sh" 2>&1 | tr -d '\r' | tail -5

echo "=== load and repack apart ==="
adb shell "sh $D/p89_load.sh L1 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/L1.log"
adb pull "$D/load-L1" "$(cygpath -w "$OUT/L1")" >/dev/null 2>&1

for tag in a1 a2 a3; do
    adb shell "sh $D/p89_bench1.sh $tag 1 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/run-$tag" "$(cygpath -w "$OUT/$tag")" >/dev/null 2>&1
done

echo "=== three reps in one process ==="
adb shell "sh $D/p89_bench1.sh b 3 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/b.log"
adb pull "$D/run-b" "$(cygpath -w "$OUT/b")" >/dev/null 2>&1

echo "=== evidence run (profile on) ==="
adb shell "sh $D/p89_evid.sh e1 $NGL" 2>&1 | tr -d '\r' | tee "$OUT/e1.log"
adb pull "$D/evid-e1" "$(cygpath -w "$OUT/e1")" >/dev/null 2>&1

echo "=== gate status ==="
bash /d/npu-gate/gate.sh status
echo "P89R_DONE"
