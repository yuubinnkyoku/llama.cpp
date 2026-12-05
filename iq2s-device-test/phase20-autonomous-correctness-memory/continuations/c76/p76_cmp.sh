#!/usr/bin/env bash
# Phase 76: pull the loader and scheduler logs of two 27B runs to compare why the
# rebased IQ2_XS build reports splits 262 where the Phase 75 spike reported 246.
set -u
export MSYS_NO_PATHCONV=1
export ANDROID_SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
B=/data/local/tmp/c46-27b
NEW=${NEW:-/data/local/tmp/c46-27b/runs/20261206-025531-20199}
OLD=${OLD:-/data/local/tmp/c46-27b/runs/20261206-005334-16080}
OUT=${OUT:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c76/p76_cmp}
mkdir -p "$OUT"

for d in "$OLD" "$NEW"; do
    n=$(basename "$d")
    echo "P76C pull $d"
    adb pull "$d/stderr.txt" "$(cygpath -w "$OUT/$n.stderr.txt")" >/dev/null 2>&1 || echo "P76C MISS $n stderr"
    adb pull "$d/stdout.txt" "$(cygpath -w "$OUT/$n.stdout.txt")" >/dev/null 2>&1 || echo "P76C MISS $n stdout"
done

echo "P76C splits_old $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/$(basename "$OLD").stderr.txt" 2>/dev/null | tail -1)"
echo "P76C splits_new $(grep -oE 'graph: nodes = [0-9]+, splits = [0-9]+' "$OUT/$(basename "$NEW").stderr.txt" 2>/dev/null | tail -1)"
echo "P76C SIZE $(wc -c "$OUT"/*.txt 2>/dev/null | tr '\n' '|')"

# which weight types the hexagon driver put on the DSP
for f in "$OUT"/*.stderr.txt; do
    echo "P76C == $f"
    grep -oE 'hexagon: [a-z_]+ [a-z0-9_:]+' "$f" 2>/dev/null | sort | uniq -c | sort -rn | head -12
    grep -iE 'iq2_xs|iq2_s|iq3|tiled|repack' "$f" 2>/dev/null | head -8
done
echo "P76C done"
