#!/system/bin/sh
# Phase 67 - prove the model presence gate works, including that it fails.
set -u
BASE=/data/local/tmp/c46-27b
cd $BASE
. ./p66_common.sh

M=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
LEN=9259510912
SHA=16c9802111aa9ef3

echo "--- 1. good path (must pass)"
p66_model_check $M $LEN $SHA
echo "rc=$?"

echo "--- 2. missing file (must FAIL)"
p66_model_check $M.nope $LEN $SHA
echo "rc=$?"

echo "--- 3. wrong size (must FAIL)"
p66_model_check $M 999 $SHA
echo "rc=$?"

echo "--- 4. wrong sha (must FAIL)"
p66_model_check $M $LEN deadbeef
echo "rc=$?"
