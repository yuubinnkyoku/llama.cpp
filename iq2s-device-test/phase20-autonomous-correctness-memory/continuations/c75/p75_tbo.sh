#!/usr/bin/env bash
# Phase 75: push a lib set and run test-backend-ops on the device for IQ2_XS.
#   p75_tbo.sh <build-dir> <device-set>
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
BUILD=${1:?build dir}
SET=${2:?set name}
L=/data/local/tmp/c46-27b/libs/$SET
B=/data/local/tmp/c46-27b

bash "$(dirname "$0")/p75_push.sh" "$BUILD" "$SET" || exit 2

adb shell "cd $B && LD_LIBRARY_PATH=$L ADSP_LIBRARY_PATH=$L GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p iq2_xs --output console" 2>&1 | tee /tmp/p75_tbo_$SET.log
RC=${PIPESTATUS[0]}
echo "TBO_RC=$RC"
echo "TBO_SUMMARY $(grep -cE '^\s+MUL_MAT' /tmp/p75_tbo_$SET.log 2>/dev/null) cases, $(grep -c 'FAIL' /tmp/p75_tbo_$SET.log 2>/dev/null) fail lines"
exit 0
