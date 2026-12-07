#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b"
D="/data/local/tmp/c81"
$ADB shell "ps -A -o PID,NAME | grep -iE 'test-backend|probe|llama' | grep -v grep" || echo "orphans=none"
$ADB push "$B/bin/probe_identity" "$D/probe_identity" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_identity"
echo "=== probe 64x256 n=32 (HTP0) ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 256 -n 32 > $D/probe1.txt 2>&1; echo EXIT=\$?"
$ADB shell "cat $D/probe1.txt"
echo "=== probe 64x256 n=64 (HMX path) ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 256 -n 64 > $D/probe2.txt 2>&1; echo EXIT=\$?"
$ADB shell "cat $D/probe2.txt"
echo "=== DONE ==="
