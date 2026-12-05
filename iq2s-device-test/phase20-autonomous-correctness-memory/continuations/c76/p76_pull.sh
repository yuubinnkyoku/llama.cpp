#!/usr/bin/env bash
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
B=/data/local/tmp/c46-27b
D=${1:-/data/local/tmp/c46-27b/runs/20261206-052548-29000}
OUT=D:/ghq/github.com/yuubinnkyoku/llama.cpp-c76/p76_crash
mkdir -p "$OUT"
adb pull "$D/stderr.txt" "$(cygpath -w "$OUT/stderr.txt")" >/dev/null 2>&1 || echo "PULL_FAIL stderr"
adb pull "$D/stdout.txt" "$(cygpath -w "$OUT/stdout.txt")" >/dev/null 2>&1 || echo "PULL_FAIL stdout"
echo "P76X sizes $(wc -c "$OUT"/*.txt 2>/dev/null | tr '\n' '|')"
echo "P76X tail stderr:"
tail -25 "$OUT/stderr.txt" 2>/dev/null
