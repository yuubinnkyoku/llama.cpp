#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81/build/c81b"
D="/data/local/tmp/c81"
$ADB push "$B/bin/probe_fused" "$D/probe_fused" 2>&1 | tail -1
$ADB shell "chmod 755 $D/probe_fused"
echo "=== HTP0: iq2_s + iq3_s (compatible LUT 18432) ==="
$ADB shell "cd $D && HEX_VERBOSE=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -iE 'fused|MUL_MAT_NX|mismatch|idx=|fusion|wtype' | head -12"
echo "=== CPU reference same graph ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b CPU -m 64 -k 256 -n 16 2>/dev/null | tail -3"
echo "=== HTP0: iq2_xs + iq3_s (incompatible LUT) ==="
$ADB shell "cd $D && HEX_VERBOSE=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_xs -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -iE 'fused|mismatch|idx=|MUL_MAT_NX' | head -8"
echo "=== DONE ==="
