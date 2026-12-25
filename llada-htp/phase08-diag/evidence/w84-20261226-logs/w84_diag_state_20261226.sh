#!/usr/bin/env bash
set -u
export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?}"
SERIAL="${NPU_ADB_SERIAL:?}"
bash /d/npu-gate/gate.sh status
echo "--- /data/local/tmp"
"${ADB}" -s "${SERIAL}" shell 'ls -la /data/local/tmp; echo ---llada; ls -la /data/local/tmp/llada 2>&1; echo ---bin; ls -la /data/local/tmp/llada/bin 2>&1; echo ---lib; ls -la /data/local/tmp/llada/lib 2>&1; echo ---models; ls -la /data/local/tmp/llada/models 2>&1; echo ---prompts; ls -la /data/local/tmp/llada/prompts 2>&1; echo ---free; df -h /data/local/tmp /tmp; grep MemAvailable /proc/meminfo'
