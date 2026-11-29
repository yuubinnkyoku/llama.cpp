#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "grep -a -i 'sched' $B/runs/p75s2/stderr.txt | head -10; echo ---; grep -a -i 'sched' $B/runs/p75s2/stdout.txt | head -5; echo ---; wc -l $B/runs/p75s2/stderr.txt"