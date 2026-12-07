#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b"
D="/data/local/tmp/c81"
$ADB push "$B/bin/probe_identity" "$D/probe_identity" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_identity"
echo "=== HTP0 iq3_s r=64 k=1024 n=1 ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 -t iq3_s 2>/dev/null | grep -vE '^ggml-hex:'"
echo "=== HTP0 iq3_s r=64 k=1024 n=2 ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 2 -t iq3_s 2>/dev/null | grep -vE '^ggml-hex:'"
echo "=== repeat n=1 (determinism) ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 -t iq3_s 2>/dev/null | grep mismatch"
echo "=== DONE ==="
