#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
for r in gsq_d32 gsqc_d32 gsq4_d32 gsqdn_defa gsqdn_d6a; do
  echo "== $r"
  $A shell "grep -a 'splits =' $B/runs/$r/stderr.txt | head -1; grep -a 'model buffer size' $B/runs/$r/stderr.txt | grep -a HTP | head -1"
done