#!/bin/bash
# Phase 81 goal 2: test-backend-ops MUL_MAT per type on HTP0.
# Run through the NPU gate:
#   bash /d/npu-gate/gate.sh with --project 27b -- bash tbo.sh <build_dir>
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="${1:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b}"
D="/data/local/tmp/c81"

$ADB shell "ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep" || echo "orphans=none"
$ADB shell "mkdir -p $D"
$ADB push "$B/bin/test-backend-ops" "$D/test-backend-ops" 2>&1 | tail -1
for l in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml.so; do
  $ADB push "$B/bin/$l" "$D/$l" 2>&1 | tail -1
done
$ADB push "$B/ggml/src/ggml-hexagon/libggml-htp-v81.so" "$D/libggml-htp-v81.so" 2>&1 | tail -1
$ADB shell "chmod 755 $D/test-backend-ops"
$ADB shell "cd $D && sha256sum *"
for t in iq2_xs iq2_s iq3_xxs iq3_s iq2_xxs; do
  echo "##### $t"
  $ADB shell "cd $D && LD_LIBRARY_PATH=$D ./test-backend-ops -o MUL_MAT -b HTP0 -p 'type_a=$t,' > $D/tbo_$t.txt 2>&1; echo EXIT=\$?"
  $ADB shell "grep -E 'tests passed|backends passed' $D/tbo_$t.txt"
done
