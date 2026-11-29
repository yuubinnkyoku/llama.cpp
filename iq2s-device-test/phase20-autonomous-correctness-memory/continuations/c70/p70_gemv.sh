#!/system/bin/sh
# Phase 70 goal 1 - typed GEMV throughput on the device, pinned.
#
# The first attempt was unusable: 2x run to run, one 0.65 GB/s outlier, because the
# frequency cap moved during the run and threads wandered onto the little cores.
# Android taskset has no -c, so pinning is not available here; the benchmark
# reports min and median across five sub-batches instead, so the spread is shown
# rather than averaged away.
#
#   sh p70_gemv.sh <tag> [cpus]
set -u
BASE=/data/local/tmp/c46-27b
. $BASE/p66_common.sh

TAG=${1:-g}
CPUS=${2:-0-7}
D=$BASE/gemv70

[ -x $D/test-gemv-perf ] || { echo "P70_ABORT no test-gemv-perf"; exit 1; }

echo "P70 start tag $TAG cpus $CPUS cap0 $(p66_cap) tz0 $(p66_tz) mem $(awk '/^MemAvailable/{print $2}' /proc/meminfo)"

for i in 1 2; do
    C0=$(p66_cap); T0=$(p66_tz)
    echo "P70 --- run $i cap0 $C0 tz0 $T0"
    env LD_LIBRARY_PATH=$D timeout -k 5 -s TERM 1200 $D/test-gemv-perf 6 200 2>&1 | sed "s/^/P70_R$i /"
    C1=$(p66_cap); T1=$(p66_tz)
    echo "P70_R$i end cap0 $C0-$C1 tz0 $T0-$T1"
done

echo "P70 stray $(ps -A -o PID,NAME | awk '/test-gemv/{printf "%s ", $1}')"
echo "P70_DONE"
