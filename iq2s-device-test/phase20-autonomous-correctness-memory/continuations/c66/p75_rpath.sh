#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "readelf -d $B/libs/decode-probe 2>/dev/null | grep -i -E 'rpath|runpath'; echo ---; cd $B/variant-split && LD_LIBRARY_PATH=$B/variant-split LD_DEBUG=libs ./decode-probe 2>&1 | grep -m3 'libggml-base' ; echo rc=\$?"