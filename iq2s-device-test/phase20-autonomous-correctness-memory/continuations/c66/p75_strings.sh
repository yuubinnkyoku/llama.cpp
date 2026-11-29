#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "for f in $B/libs/libggml.so $B/variant-diag/libggml.so; do echo \$f; strings \$f 2>/dev/null | grep -c 'ggml-sched-split'; done"