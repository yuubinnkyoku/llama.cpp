#!/usr/bin/env bash
# W7: one gate hold, two arms of the same mask. The two step probe proves the plan runs and prints
# the split plan; the production length arm then gives speed and frame hashes.
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASK="${MASK:-0x1ff}"
PROBE="${PROBE:-1}"

if [ "${PROBE}" = 1 ]; then
  MASK="${MASK}" STEPS=2 FRAMES=2 TRACE=1 TAG="p${MASK}" bash "${S}/run-one.sh" || { echo "== two step probe failed, stop"; exit 1; }
  sleep 20
fi
MASK="${MASK}" STEPS="${STEPS:-100}" FRAMES="${FRAMES:-2}" TRACE=0 TAG="m${MASK}" bash "${S}/run-one.sh"
