#!/usr/bin/env bash
# Phase 92: tbo perf A/B for the n=1 w8a8 experiment (w8a8-n1 env off = HVX, on = w8a8 pad).
#   p92_ab.sh [rounds]
# Alternates off/on within each round for every shape.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.." || exit 1
ROUNDS=${1:-3}

# n=1 (GO judgement) and n=4/n=8 (pad cost reference)
SPECS=(
  "m=4096,n=1,k=14336"
  "m=17408,n=1,k=5120"
  "m=5120,n=1,k=17408"
  "m=10240,n=1,k=5120"
  "m=6144,n=1,k=5120"
  "m=5120,n=1,k=6144"
  "m=4096,n=4,k=14336"
  "m=4096,n=8,k=14336"
  "m=17408,n=4,k=5120"
  "m=17408,n=8,k=5120"
)

for spec in "${SPECS[@]}"; do
    name=$(echo "$spec" | sed 's/[=,]/_/g')
    for r in $(seq 1 "$ROUNDS"); do
        bash "$HERE/p92_phase.sh" tbo "ab_${name}_off${r}" perf 0 "type_a=tq1_0,type_b=f32,$spec," >/dev/null 2>&1
        bash "$HERE/p92_phase.sh" tbo "ab_${name}_on${r}" perf 1 "type_a=tq1_0,type_b=f32,$spec," >/dev/null 2>&1
        echo "P92AB $name round $r done"
    done
done
echo P92AB_DONE
