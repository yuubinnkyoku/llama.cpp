#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b"
D="/data/local/tmp/c81"
$ADB push "$B/bin/probe_identity" "$D/probe_identity" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_identity"
TOT=0
for rk in "64 256" "128 256" "256 256" "64 512" "128 512" "256 512" "32 1024" "64 1024" "128 1024"; do
  set -- $rk
  for n in 1 2 16 64; do
    OUT=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r $1 -k $2 -n $n 2>/dev/null | grep -E 'TOTAL mismatch' | awk '{print \$4}'")
    echo "r=$1 k=$2 n=$n -> mismatch=$OUT"
    TOT=$((TOT+OUT))
  done
done
echo "GRAND_TOTAL_MISMATCH=$TOT"
echo "=== DONE ==="
