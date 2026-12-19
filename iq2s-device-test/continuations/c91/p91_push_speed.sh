#!/usr/bin/env bash
# Phase 91: one gate session = push the c91 build, then 3 tg128 speed runs at ngl 65.
#   gate.sh with --project tq1_0 -- env ANDROID_SERIAL=<serial> bash p91_push_speed.sh [tags...]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.." || exit 1
TAGS=("$@")
[ ${#TAGS[@]} -gt 0 ] || TAGS=(g1 g2 g3)
bash "$HERE/p89_push.sh" build/r89 || exit 1
bash "$HERE/p91_phase.sh" speed "${TAGS[@]}"
