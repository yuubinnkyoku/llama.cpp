#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
$ADB shell "ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep" || echo "orphans=none"
for t in iq2_xs iq2_s iq3_xxs iq3_s iq2_xxs; do
  echo "##### $t"
  $ADB shell "cd $D && LD_LIBRARY_PATH=$D ./test-backend-ops -o MUL_MAT -b HTP0 -p 'type_a=$t,' > $D/tbo_$t.txt 2>&1; echo EXIT=\$?"
  $ADB shell "grep -cE '^\s+MUL_MAT' $D/tbo_$t.txt; tail -3 $D/tbo_$t.txt"
done
echo "=== DONE ==="
