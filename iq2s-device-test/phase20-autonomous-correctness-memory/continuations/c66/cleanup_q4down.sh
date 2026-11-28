#!/bin/bash
# Cleanup: remove the rejected Q4_0 requant model, keep the GSQ source model.
set -u
export MSYS_NO_PATHCONV=1
if [ -z "${ANDROID_SERIAL:-}" ]; then
  export ANDROID_SERIAL=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
fi
A=adb
B=/data/local/tmp/c61-inkling2
$A shell "df -h /data | tail -1; ls -l $B/models"
$A shell "rm -f $B/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4down.gguf; df -h /data | tail -1; ls -l $B/models"
echo "== done"