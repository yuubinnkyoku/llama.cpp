#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
echo "=== 2-run determinism: iq3_s r=64 k=1024 n=1 ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 -t iq3_s 2>/dev/null | grep 'idx='" 
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 -t iq3_s 2>/dev/null | grep 'idx='"
echo "=== the 9 shapes x n{1,2,16,64}, all 4 types, saved to file ==="
$ADB shell "cd $D && for rk in '64 256' '128 256' '256 256' '64 512' '128 512' '256 512' '32 1024' '64 1024' '128 1024'; do set -- \$rk; for n in 1 2 16 64; do echo -n \"r=\$1 k=\$2 n=\$n \"; LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r \$1 -k \$2 -n \$n 2>/dev/null | grep TOTAL; done; done > $D/probe_all.txt 2>&1; echo EXIT=\$?"
$ADB shell "grep -c 'TOTAL mismatch = 0' $D/probe_all.txt; grep -v 'TOTAL mismatch = 0' $D/probe_all.txt"
echo "=== DONE ==="
