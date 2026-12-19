#!/usr/bin/env bash
# Phase 92: one gate session = push the c92 build, probe, then tbo test env off and on.
#   gate.sh with --project tq1_0 -- env ANDROID_SERIAL=<serial> bash p92_push_run.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.." || exit 1
bash "$HERE/../c91/p89_push.sh" build/r89 || exit 1
bash "$HERE/p92_phase.sh" probe
bash "$HERE/p92_phase.sh" tbo t92_off test 0 'type_a=tq1_0,'
bash "$HERE/p92_phase.sh" tbo t92_on  test 1 'type_a=tq1_0,'
