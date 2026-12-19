import re
from collections import Counter

lines = open(r"..\c89\logs\short\e2\cli.err", errors="replace").read().splitlines()
gn = []
bn = []
for l in lines:
    m = re.search(r"graph-compute n_nodes (\d+)", l)
    if m:
        gn.append(int(m.group(1)))
    m2 = re.search(r"OPBATCH\|----\|n-ops (\d+)", l)
    if m2:
        bn.append(int(m2.group(1)))
print(len(gn), len(bn), "equal?", gn == bn)
print(Counter(gn).most_common(12))
print("sum n_nodes", sum(gn))
