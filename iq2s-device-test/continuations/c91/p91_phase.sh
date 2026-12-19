#!/usr/bin/env bash
# Phase 91 host driver. The caller wraps this in npu-gate:
#   bash /d/npu-gate/gate.sh with --project tq1_0 -- env ANDROID_SERIAL=<serial> \
#        bash p91_phase.sh <mode> ...
#
# modes:
#   probe                    device inventory (model sha, mem, battery, cap, thermal)
#   speed <tag> [<tag> ...]  decode-only llama-bench run each (r=1, -p 0 -n 128, ngl 65)
#   prof <tag> [ngl] [ntok]  -v + GGML_HEXAGON_PROFILE=1 llama-completion decode run
#   htim <tag>               GGML_HEXAGON_HOST_TIMING=1 llama-bench run (no -v)
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
D=/data/local/tmp/c89
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$HERE/logs
MODE=${1:-probe}
shift || true
. "$HERE/p91_common.sh"
require_serial P91
mkdir -p "$OUT"

for f in p91_info.sh p91_bench1.sh p91_prof.sh p91_profbench.sh p91_cleanup.sh; do
    adb push "$(cygpath -w "$HERE/$f")" "$D/$f" >/dev/null 2>&1
    adb shell "chmod 755 $D/$f"
done

case "$MODE" in
  probe)
    adb shell "sh $D/p91_info.sh" 2>&1 | tr -d '\r' | tee "$OUT/probe.log"
    ;;
  speed)
    for tag in "$@"; do
        echo "=== speed $tag ==="
        adb shell "sh $D/p91_cleanup.sh" 2>&1 | tr -d '\r' | grep -E "P91C before|P91C after"
        adb shell "sh $D/p91_bench1.sh $tag 1 65" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
        adb pull "$D/run-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    done
    ;;
  htim)
    tag=${1:?tag required}
    ntok=${2:-128}
    echo "=== htim $tag ==="
    adb shell "sh $D/p91_cleanup.sh" 2>&1 | tr -d '\r' | grep -E "P91C before|P91C after"
    adb shell "HTIM=1 NT=$ntok sh $D/p91_bench1.sh $tag 1 65" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/run-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  prof)
    tag=${1:?tag required}
    ngl=${2:-65}
    ntok=${3:-32}
    echo "=== prof $tag ngl $ngl ntok $ntok ==="
    adb shell "sh $D/p91_cleanup.sh" 2>&1 | tr -d '\r' | grep -E "P91C before|P91C after"
    adb shell "sh $D/p91_prof.sh $tag $ngl $ntok" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/prof-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  profbench)
    tag=${1:?tag required}
    ntok=${2:-24}
    echo "=== profbench $tag ntok $ntok ==="
    adb shell "sh $D/p91_cleanup.sh" 2>&1 | tr -d '\r' | grep -E "P91C before|P91C after"
    adb shell "sh $D/p91_profbench.sh $tag $ntok 65" 2>&1 | tr -d '\r' | tee "$OUT/$tag.log"
    adb pull "$D/pbench-$tag" "$(cygpath -w "$OUT")" >/dev/null 2>&1
    ;;
  *)
    echo "P91 unknown mode $MODE"; exit 2;;
esac
echo "P91_PHASE_DONE $MODE"
