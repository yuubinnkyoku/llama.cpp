#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
for k in 256 512 768 1024 1280 2048; do
  for n in 1 16; do
    OUT=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k $k -n $n -t iq3_s 2>/dev/null | grep -E 'mismatch' | head -1")
    echo "k=$k n=$n : $OUT"
  done
done
echo "=== DONE ==="
