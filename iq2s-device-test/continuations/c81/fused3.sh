#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
for pair in "iq2_s iq2_s" "iq3_s iq3_s" "iq2_s iq3_s" "iq2_xs iq3_s" "iq2_xxs iq3_xxs" "iq2_xxs iq2_xs"; do
  set -- $pair
  R=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_fused -a $1 -c $2 -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -E 'fused |dspqueue|Aborted' | head -2")
  echo "$1+$2 => $R"
done
echo "=== DONE ==="
