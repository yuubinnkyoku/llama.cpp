#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c79/build/c79"
D="/data/local/tmp/c81_old"
$ADB shell "mkdir -p $D"
$ADB push "$B/bin/libggml-base.so" "$D/libggml-base.so" 2>&1 | tail -1
$ADB push "$B/bin/libggml-cpu.so" "$D/libggml-cpu.so" 2>&1 | tail -1
$ADB push "$B/bin/libggml-hexagon.so" "$D/libggml-hexagon.so" 2>&1 | tail -1
$ADB push "$B/bin/libggml.so" "$D/libggml.so" 2>&1 | tail -1
$ADB push "$B/ggml/src/ggml-hexagon/libggml-htp-v81.so" "$D/libggml-htp-v81.so" 2>&1 | tail -1
$ADB push "D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b/bin/probe_identity" "$D/probe_identity" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_identity"
echo "=== OLD (c79 base d80eed8d8) HTP0 iq3_s r=64 k=1024 n=1 ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 -t iq3_s 2>/dev/null | grep -vE '^ggml-hex:'"
echo "=== OLD all 4 types r=64 k=1024 n=1 ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 2>/dev/null | grep -vE '^ggml-hex:'"
echo "=== DONE ==="
