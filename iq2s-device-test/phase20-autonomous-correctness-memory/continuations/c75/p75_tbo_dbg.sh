#!/usr/bin/env bash
# Phase 75: isolate the IQ2_XS failure. IQ2_XXS is the control.
#   p75_tbo_dbg.sh <device-set>
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
SET=${1:-up75xs}
L=/data/local/tmp/c46-27b/libs/$SET
B=/data/local/tmp/c46-27b

run() {
    tag=$1; shift
    echo "===== $tag ====="
    adb shell "cd $B && LD_LIBRARY_PATH=$L ADSP_LIBRARY_PATH=$L GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 $* ./tbo75/test-backend-ops test -o MUL_MAT -p iq2_xs --output console" 2>&1 | grep -E "ERR|NaN|passed|FAIL|not supported|MUL_MAT\(type_a=iq2_xs,type_b=f32,m=(16|64),n=(1|16),k=256" | head -20
}

echo "===== control iq2_xxs ====="
adb shell "cd $B && LD_LIBRARY_PATH=$L ADSP_LIBRARY_PATH=$L GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p iq2_xxs --output console" 2>&1 | grep -E "ERR|NaN|passed|FAIL" | head -10

run "iq2_xs MM_SELECT=1 (HVX only)" "GGML_HEXAGON_MM_SELECT=1"
run "iq2_xs MM_SELECT=2 (f16 HMX)" "GGML_HEXAGON_MM_SELECT=2"
run "iq2_xs MM_SELECT=3 (default)" "GGML_HEXAGON_MM_SELECT=3"
