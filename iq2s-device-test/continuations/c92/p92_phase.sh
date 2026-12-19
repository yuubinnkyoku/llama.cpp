#!/usr/bin/env bash
# Phase 92 host driver (npu-gate wrapper is the caller):
#   bash /d/npu-gate/gate.sh with --project tq1_0 -- env ANDROID_SERIAL=<serial> bash p92_phase.sh <mode> ...
#
# modes:
#   probe                                   device inventory
#   tbo <tag> <test|perf> <n1:0|1> <filter> test-backend-ops with the W8A8_N1 env toggled
#   speed <tag> <n1> [ngl]                  llama-bench -p 0 -n 128 -r 1 (n_ctx=128)
#   prof <tag> <n1> [ntok]                  llama-bench -v + GGML_HEXAGON_PROFILE=1 (ntok default 24)
#   short <tag> <n1> [ntok]                 llama-completion short decode run (temp 0, seed 42)
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs
MODE=${1:-probe}
shift || true
. "$HERE/p92_common.sh"
require_serial P92
mkdir -p "$OUT"

for f in p92_tbo.sh p92_bench1.sh p92_profbench.sh p92_short.sh p92_info.sh p92_cleanup.sh; do
    adb push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
    adb shell "chmod 755 $D/$f"
done

case "$MODE" in
  probe)
    adb shell "sh $D/p92_info.sh" 2>&1 | tr -d '\r' | tee "$OUT/probe.log"
    ;;
  tbo)
    tag=${1:?tag required}; tmode=${2:-test}; n1=${3:-0}; filter=${4:-type_a=tq1_0,}
    echo "=== tbo $tag mode $tmode n1 $n1 filter $filter ==="
    adb shell "sh $D/p92_tbo.sh $tag $tmode $n1 '$filter'" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/tbo92-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  speed)
    tag=${1:?tag required}; n1=${2:-0}; ngl=${3:-65}
    echo "=== speed $tag n1=$n1 ngl=$ngl ==="
    adb shell "W8A8_N1=$n1 sh $D/p92_bench1.sh $tag 1 $ngl" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/run-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  prof)
    tag=${1:?tag required}; n1=${2:-0}; ntok=${3:-24}
    echo "=== prof $tag n1=$n1 ntok=$ntok ==="
    adb shell "W8A8_N1=$n1 sh $D/p92_profbench.sh $tag $ntok 65" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/pbench-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  short)
    tag=${1:?tag required}; n1=${2:-0}; ntok=${3:-24}
    echo "=== short $tag n1=$n1 ntok=$ntok ==="
    adb shell "sh $D/p92_short.sh $tag $n1 65 $ntok" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/short-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  *)
    echo "P92 unknown mode $MODE"; exit 2;;
esac
echo "P92_PHASE_DONE $MODE"
