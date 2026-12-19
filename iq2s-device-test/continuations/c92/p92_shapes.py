#!/usr/bin/env python3
"""Phase 92 prep: top decode matmul shapes from the Phase 91 p1 profile log."""
import re
from collections import defaultdict

path = r"..\c91\logs\prof-p1\cli.err"
lines = open(path, errors="replace").read().splitlines()

# skip the prompt: start after the 11th OPBATCH line
seen = 0
start = 0
for i, l in enumerate(lines):
    if "profile-op OPBATCH" in l:
        seen += 1
        if seen == 11:
            start = i
            break

agg = defaultdict(lambda: [0, 0])
for l in lines[start:]:
    m = re.search(r"profile-op (\S+)\|.*?\|([^|]+)\|([^|]+)\|.*?\|usec (\d+)", l)
    if not m:
        continue
    op, dims, types, usecs = m.group(1), m.group(2), m.group(3), int(m.group(4))
    key = (op, dims, types)
    agg[key][0] += usecs
    agg[key][1] += 1

tot = sum(v[0] for v in agg.values())
print("total decode usec", tot)
for (op, dims, types), (u, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:25]:
    print("%9d %5.1f%% n=%4d %-22s %s | %s" % (u, 100.0 * u / tot, n, op, dims[:70], types[:40]))
