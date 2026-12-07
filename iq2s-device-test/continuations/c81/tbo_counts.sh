#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
for t in iq2_xs iq2_s iq3_xxs iq3_s iq2_xxs; do
  echo "##### $t"
  $ADB shell "grep -c 'MUL_MAT(type_a=$t' $D/tbo_$t.txt"
  $ADB shell "grep -E 'tests passed|backends passed|Skipping' $D/tbo_$t.txt | head -3"
done
echo "=== DONE ==="
