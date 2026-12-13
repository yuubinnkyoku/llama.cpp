#!/bin/bash
# Phase 84 goal 2: mixed-type fusion matrix, test-backend-ops and the identity probe
# on the rebased 6 commit branch. Same grid as Phase 82, plus IQ4_XS.
# Run through the NPU gate:
#   bash /d/npu-gate/gate.sh with --project 27b -- bash run_c84.sh <build_dir>
set -u
export MSYS_NO_PATHCONV=1
ADB="adb -s 192.168.55.15:5555"
B="${1:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84/build/r84}"
D="/data/local/tmp/c84"

echo "=== adb connect ==="
adb connect 192.168.55.15:5555 2>&1 | tail -1
STATE=""
for i in $(seq 1 20); do
  STATE=$($ADB get-state 2>/dev/null | tr -d '\r')
  if [ "$STATE" = "device" ]; then break; fi
  sleep 3
done
adb devices | tr -d '\r'
if [ "$STATE" != "device" ]; then
  echo "DEVICE_NOT_AVAILABLE state=$STATE"
  exit 90
fi
echo "=== device ==="
$ADB shell "getprop ro.product.model; uptime" | tr -d '\r'

echo "=== orphans before ==="
$ADB shell "ps -A -o PID,NAME | grep -iE 'test-backend|probe|llama' | grep -v grep" || echo "orphans=none"

$ADB shell "mkdir -p $D"
$ADB push "$B/bin/test-backend-ops" "$D/test-backend-ops" 2>&1 | tail -1
for l in libggml-base.so libggml-cpu.so libggml-hexagon.so libggml.so; do
  $ADB push "$B/bin/$l" "$D/$l" 2>&1 | tail -1
done
$ADB push "$B/ggml/src/ggml-hexagon/libggml-htp-v81.so" "$D/libggml-htp-v81.so" 2>&1 | tail -1
for p in probe_fused probe_identity; do
  $ADB push "$B/bin/$p" "$D/$p" 2>&1 | tail -1
  $ADB shell "chmod 755 $D/$p"
done
$ADB shell "chmod 755 $D/test-backend-ops"
echo "=== device hashes ==="
$ADB shell "cd $D && sha256sum libggml-htp-v81.so libggml-hexagon.so libggml-cpu.so libggml-base.so" | tr -d '\r'

echo "=== P1: fused pair matrix (fusion ON vs OFF) ==="
for pair in "iq2_s iq3_s" "iq2_xxs iq2_xs" "iq2_xxs iq3_xxs" "iq2_xs iq3_xxs" \
            "iq2_xs iq3_s" "iq2_xs iq2_s" "iq2_s iq2_s" "iq3_s iq3_s" \
            "iq3_xxs iq3_xxs" "iq2_xs iq2_xs" "iq2_xxs iq2_xxs" \
            "iq4_xs iq4_xs" "iq4_xs q4_k" "iq4_xs iq2_s" "iq4_xs iq2_xxs"; do
  set -- $pair
  A=$1
  C=$2
  ON=$($ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 GGML_HEXAGON_VERBOSE=1 LD_LIBRARY_PATH=$D ./probe_fused -a $A -c $C -b HTP0 -m 64 -k 256 -n 16 2>&1" | tr -d '\r')
  OFF=$($ADB shell "cd $D && GGML_HEXAGON_OPFUSION=0 GGML_HEXAGON_VERBOSE=1 LD_LIBRARY_PATH=$D ./probe_fused -a $A -c $C -b HTP0 -m 64 -k 256 -n 16 2>&1" | tr -d '\r')
  ON_H=$(echo "$ON" | grep -o 'out_hash=[0-9a-f]*' | tail -1)
  OFF_H=$(echo "$OFF" | grep -o 'out_hash=[0-9a-f]*' | tail -1)
  ON_M=$(echo "$ON" | grep -E 'mismatch' | tail -1)
  ON_NX=$(echo "$ON" | grep -c 'execute-op MUL_MAT_NX')
  OFF_NX=$(echo "$OFF" | grep -c 'execute-op MUL_MAT_NX')
  ON_ERR=$(echo "$ON" | grep -cE 'dspqueue|Aborted|0x0000002e')
  if [ "$ON_H" = "$OFF_H" ]; then SAME=same; else SAME=diff; fi
  echo "PAIR $A+$C nx_on=$ON_NX nx_off=$OFF_NX hash=$SAME err=$ON_ERR"
  echo "  ON : $ON_M $ON_H"
  echo "  OFF: $(echo "$OFF" | grep -E 'mismatch' | tail -1) $OFF_H"
done

echo "=== P2: shapes for iq2_s+iq3_s (must not crash) ==="
for spec in "16 1" "64 8" "256 1" "512 16" "64 64"; do
  set -- $spec
  R=$($ADB shell "cd $D && GGML_HEXAGON_OPFUSION=1 GGML_HEXAGON_VERBOSE=1 LD_LIBRARY_PATH=$D ./probe_fused -a iq2_s -c iq3_s -b HTP0 -m $1 -k 1024 -n $2 2>&1" | tr -d '\r' | grep -E 'mismatch|dspqueue|Aborted|execute-op MUL_MAT_NX' | tail -2 | tr '\n' ' ')
  echo "SHAPE m=$1 k=1024 n=$2 => $R"
done

echo "=== P3: test-backend-ops per type ==="
for t in iq2_xs iq2_s iq3_xxs iq3_s iq2_xxs iq4_xs; do
  E=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./test-backend-ops -o MUL_MAT -b HTP0 -p 'type_a=$t,' > $D/tbo_$t.txt 2>&1; echo EXIT=\$?" | tr -d '\r')
  echo "TBO $t $E"
  $ADB shell "grep -E 'tests passed|backends passed' $D/tbo_$t.txt" | tr -d '\r'
done

echo "=== P4: identity probe 9 shapes x 4 n ==="
TOT=0
for rk in "64 256" "128 256" "256 256" "64 512" "128 512" "256 512" "32 1024" "64 1024" "128 1024"; do
  set -- $rk
  for n in 1 2 16 64; do
    OUT=$($ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r $1 -k $2 -n $n 2>/dev/null | grep -E 'TOTAL mismatch' | awk '{print \$4}'" | tr -d '\r')
    echo "ID r=$1 k=$2 n=$n -> mismatch=$OUT"
    TOT=$((TOT+OUT))
  done
done
echo "GRAND_TOTAL_MISMATCH=$TOT"

echo "=== per-type probe (64x1024 n=1) ==="
$ADB shell "cd $D && LD_LIBRARY_PATH=$D ./probe_identity -b HTP0 -r 64 -k 1024 -n 1 2>/dev/null | grep -E 'values|supports_op'" | tr -d '\r'

echo "=== orphans after ==="
$ADB shell "ps -A -o PID,NAME | grep -iE 'test-backend|probe|llama' | grep -v grep" || echo "orphans=none"
echo "=== DONE ==="
