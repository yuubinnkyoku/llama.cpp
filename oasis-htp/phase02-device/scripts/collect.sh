#!/usr/bin/env bash
# Build the evidence files from the run directories that measure.sh fills.
# usage: collect.sh <runs dir> <artifacts dir>
set -euo pipefail

RUNS=${1:-/d/tmp/oasis-w2/runs}
OUT=${2:-oasis-htp/phase02-device/artifacts}
mkdir -p "$OUT"

# one file per measurement group, in the order the report cites them
group() {
    local dst=$1
    shift
    : > "$OUT/$dst"
    for name in "$@"; do
        local dir="$RUNS/$name"
        [ -d "$dir" ] || continue
        {
            echo "== $name =="
            if [ -f "$dir/run.log" ]; then cat "$dir/run.log"; fi
            if [ -f "$dir/rc" ]; then echo "exit $(cat "$dir/rc")"; fi
            if [ -f "$dir/mem.log" ]; then
                awk 'NR==1{f=$2} {l=$2; if (NR==1||$2<min) min=$2; n++} END{printf "memavailable_kb first %d min %d last %d samples %d\n", f, min, l, n}' "$dir/mem.log"
            fi
            if [ -f "$dir/proc.log" ]; then
                # two formats: "time rss swap" and "time VmRSS: n kB VmSwap: n kB ..."
                awk '{ r=""; s=""
                       for (i=1;i<=NF;i++) {
                         if ($i=="VmRSS:") r=$(i+1)
                         if ($i=="VmSwap:") s=$(i+1)
                       }
                       if (r=="") { r=$2; s=$3 }
                       if (NR==1||r>rss) rss=r
                       if (s>sw) sw=s
                       last=r }
                     END{printf "rss_kb peak %d last %d swap_kb peak %d\n", rss, last, sw}' "$dir/proc.log"
            fi
            echo
        } >> "$OUT/$dst"
    done
}

group load.txt        load-f16 load-f16-dump final-load
group rollout-f32.txt roll-f32 roll-f32-repeat
group rollout-f16.txt roll-f16 roll-f16-repeat frames-f16 final-roll-f16
group frames.txt      frames-f16 cpuframes
group timing.txt      tim8a tim6 tim8b ab8-1 ab6-1 ab8-2 ab6-2 ab8-3 ab6-3 base8a base6 base8b stable8 final8
group t32.txt         t32

# per second clocks of the runs that show the clock drop
: > "$OUT/clock.txt"
for name in final8 base8b stable8 t32; do
    [ -f "$RUNS/$name/mem.log" ] || continue
    echo "== $name (time memavailable swapfree cpu0 cpu6) ==" >> "$OUT/clock.txt"
    head -14 "$RUNS/$name/mem.log" >> "$OUT/clock.txt"
    echo >> "$OUT/clock.txt"
done

ls -l "$OUT"
