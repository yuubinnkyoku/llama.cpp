#!/usr/bin/env python3
"""Phase 87 audit: aggregate the hexagon supports-op lines of a verbose run.

Usage: p87_opaudit.py <llama-cli -v log>

Prints (op, weight type, verdict) counts and, for tq1_0 MUL_MAT, the number of
distinct tensors and the few cases that were accepted (empty batches).
"""
import collections
import re
import sys

path = sys.argv[1]
lines = open(path, encoding="utf-8", errors="replace").read().splitlines()

agg = collections.Counter()
names = collections.defaultdict(set)

for line in lines:
    if "supports-op" not in line:
        continue
    m = re.search(r"supports-op (\w+)\|([^|]*)\|([^|]*)\|([^|]*)\|", line)
    if not m:
        continue
    op, name, shapes, types = m.group(1), m.group(2), m.group(3), m.group(4)
    wtype = types.split(" x ")[0]
    supp = line.rstrip().endswith("yes")
    agg[(op, wtype, supp)] += 1
    names[(op, wtype, supp)].add(name.split(" x ")[0][:40])

print("%-16s %-8s %-3s %7s %8s" % ("op", "type", "yes/no", "queries", "tensors"))
for k in sorted(agg, key=lambda x: (x[0], x[1], -x[2])):
    print("%-16s %-8s %-3s %7d %8d" % (k[0], k[1], "yes" if k[2] else "no", agg[k], len(names[k])))

key = ("MUL_MAT", "tq1_0", False)
print()
print("tq1_0 MUL_MAT rejected: %d queries over %d tensors" % (agg[key], len(names[key])))
print("accepted tq1_0 MUL_MAT (empty batch):")
for k in sorted(agg):
    if k[0] == "MUL_MAT" and k[1] == "tq1_0" and k[2]:
        print("  %d queries over %d tensors" % (agg[k], len(names[k])))
