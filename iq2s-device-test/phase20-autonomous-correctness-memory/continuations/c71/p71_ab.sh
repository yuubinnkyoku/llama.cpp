#!/system/bin/sh
# Phase 71 - A/B the iq1_m change at matched cap.
#
# The first attempt compared a run that started at cap 1,785,600 against Phase 70's
# run at a steady 2,112,000, and every type looked slower including q2_K which was
# not touched. That is the cap, not the kernel. This alternates base and new and
# keeps only runs whose cap held still.
#
#   sh p71_ab.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
. $BASE/p66_common.sh
D=$BASE/gemv70
TAG=${1:-ab}

one() {  # $1 label, $2 cpu file
    L=$1; F=$2
    cp $D/$F $D/libggml-cpu.so
    C0=$(p66_cap)
    OUT=$(env LD_LIBRARY_PATH=$D timeout -k 5 -s TERM 600 $D/test-gemv-perf 6 200 2>&1 | grep -E "iq1_m +k +6144")
    C1=$(p66_cap)
    echo "P71AB $L cap $C0-$C1 $OUT"
}

echo "P71AB start tag $TAG"
one base libggml-cpu.so.base
one new  libggml-cpu.so.c71new
one base libggml-cpu.so.base
one new  libggml-cpu.so.c71new
# leave the base in place so the measurement dir matches its original state
cp $D/libggml-cpu.so.base $D/libggml-cpu.so
echo "P71AB restored $(sha256sum $D/libggml-cpu.so | cut -c1-16)"
echo "P71AB_DONE"
