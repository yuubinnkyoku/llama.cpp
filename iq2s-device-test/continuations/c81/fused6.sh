#!/bin/bash
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
D="/data/local/tmp/c81"
for spec in "16 1" "64 8" "256 1" "512 16"; do
  set -- $spec
  R=$($ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m $1 -k 1024 -n $2 2>&1 | grep -E 'fused |dspqueue|Aborted' | head -1")
  echo "m=$1 k=1024 n=$2 => $R"
done
echo "=== DONE ==="
