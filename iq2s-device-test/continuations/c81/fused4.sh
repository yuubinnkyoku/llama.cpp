#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
echo "=== iq2_s+iq3_s fusion ON ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -E 'fused |dspqueue|Aborted' | head -2"
echo "=== iq2_s+iq3_s fusion OFF ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=0 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m 64 -k 256 -n 16 2>&1 | grep -E 'fused |dspqueue|Aborted' | head -2"
echo "=== iq2_s+iq3_s fusion OFF, CPU ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=0 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b CPU -m 64 -k 256 -n 16 2>/dev/null | tail -2"
echo "=== iq2_s+iq3_s fusion ON, larger n=64 ==="
$ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m 64 -k 256 -n 64 2>&1 | grep -E 'fused |dspqueue|Aborted' | head -2"
echo "=== DONE ==="
