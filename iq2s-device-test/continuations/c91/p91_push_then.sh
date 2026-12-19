#!/usr/bin/env bash
# Phase 91: one gate session = push the c91 build, then run p91_phase.sh <mode> ...
#   gate.sh with --project tq1_0 -- env ANDROID_SERIAL=<serial> bash p91_push_then.sh htim h3 128
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.." || exit 1
bash "$HERE/p89_push.sh" build/r89 || exit 1
bash "$HERE/p91_phase.sh" "$@"
