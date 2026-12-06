#!/usr/bin/env bash
# Phase 77 final check: identity probes, the IQ2 test-backend-ops rows and one 27B
# pass with the final lib set. Wrap with the NPU gate.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SET=${SET:-up77}
bash "$HERE/p77_probe.sh" || echo "P77F PROBE_RC $?"
bash "$HERE/p77_run.sh" "$SET" p77final 44 128 || echo "P77F RUN_RC $?"
echo "P77F done"
