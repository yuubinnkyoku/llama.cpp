#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "grep -a -i -E 'opfilter|op filter|not supported|offload|mix' $B/runs/gsq_d32/stderr.txt | head -20"
echo "--- lines"
$A shell "wc -l $B/runs/gsq_d32/stderr.txt"