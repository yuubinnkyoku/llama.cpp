#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
for r in 8 16 32 64 96 128; do
  OUT=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r $r -k 1024 -n 1 -t iq3_s 2>/dev/null | grep -E 'mismatch|idx='")
  echo "rows=$r : $OUT"
done
echo "=== DONE ==="
