#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b"
D="/data/local/tmp/c81_old"
$ADB push "$B/bin/probe_fused" "$D/probe_fused" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_fused"
echo "=== OLD (d80eed8d8, no 33861) iq2_s+iq3_s fusion ON ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -E 'fused |dspqueue|Aborted|no' | head -3"
echo "=== OLD iq2_xs+iq3_s fusion ON ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_xs -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -E 'fused |dspqueue|Aborted|no' | head -3"
echo "=== OLD iq2_s+iq3_s CPU (fusion irrelevant) ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b CPU -m 64 -k 256 -n 16 2>/dev/null | tail -2"
echo "=== DONE ==="
