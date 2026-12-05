#!/usr/bin/env bash
# Phase 75 device probe 2: run53.sh, model path, standard lib backups.
set -u
ADB=adb
B=/data/local/tmp/c46-27b

echo "== run53.sh =="
$ADB shell "cat $B/run53.sh"
echo "== model files =="
$ADB shell "ls -la $B/*.gguf $B/models/* 2>/dev/null | head -20"
echo "== libs of interest =="
$ADB shell "ls -la $B/libs | grep -E 'orig|c44bak|c62g2|c58x4|libllama|decode-probe|up6|up75'"
echo "== libs dirs =="
$ADB shell "ls -d $B/libs/*/ 2>/dev/null"
echo "== stock hashes =="
$ADB shell "sha256sum $B/libs/libggml-base.so.orig $B/libs/libggml-cpu.so.c44bak $B/libs/libggml-hexagon.so.c62g2 $B/libs/libggml-htp-v81.so.c58x4 2>/dev/null"
