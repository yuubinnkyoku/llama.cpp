#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "grep -a -E 'cannot be used with preferred buffer type|using HTP0:0|unknown|unsupported|repack' $B/runs/gsq_load/stderr.txt | head -20"
$A shell "grep -a -c 'using HTP0:0' $B/runs/gsq_load/stderr.txt; grep -a -c 'using CPU' $B/runs/gsq_load/stderr.txt"