#!/system/bin/sh
# Phase 70 goal 1 - is the GEMV compute bound or bandwidth bound?
#
# Bandwidth does not care how many threads ask for it. If GB/s stays flat as
# threads go 1 -> 2 -> 6, the kernel is limited by memory and no amount of kernel
# work will help. If GB/s scales with threads, it is limited by compute and the
# headroom is real.
#
#   sh p70_scaling.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
. $BASE/p66_common.sh

TAG=${1:-s}
D=$BASE/gemv70

[ -x $D/test-gemv-perf ] || { echo "P70S_ABORT no test-gemv-perf"; exit 1; }

echo "P70S start tag $TAG cap0 $(p66_cap) tz0 $(p66_tz)"

for NT in 1 2 6; do
    C0=$(p66_cap)
    echo "P70S --- threads $NT cap0 $C0"
    env LD_LIBRARY_PATH=$D timeout -k 5 -s TERM 1800 $D/test-gemv-perf $NT 200 2>&1 | grep -E "GBps" | sed "s/^/P70S_T$NT /"
    echo "P70S_T$NT end cap0 $C0-$(p66_cap)"
done

echo "P70S stray $(ps -A -o PID,NAME | awk '/test-gemv/{printf "%s ", $1}')"
echo "P70S_DONE"
