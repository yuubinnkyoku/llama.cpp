import re

lines = open(r"..\c89\logs\short\e2\cli.err", errors="replace").read().splitlines()

# Walk the log: after an OPBATCH line the next n-ops profile-op lines belong to that batch.
batches = []  # list of dict(n=, usec=, ops=[name,...])
cur = None
for l in lines:
    m = re.search(r"profile-op OPBATCH\|----\|n-ops (\d+)\|.*\|usec (\d+)", l)
    if m:
        cur = {"n": int(m.group(1)), "usec": int(m.group(2)), "ops": [], "i": len(batches)}
        batches.append(cur)
        continue
    if " profile-op " in l and cur is not None and len(cur["ops"]) < cur["n"]:
        mm = re.search(r"profile-op (\S+?)\|", l)
        if mm:
            cur["ops"].append(mm.group(1))

print("batches", len(batches))
# find decode window: after the second big batch (index 177 in previous numbering)
big_idx = [i for i, b in enumerate(batches) if b["n"] > 100]
print("big idx", big_idx, [batches[i]["n"] for i in big_idx])
if len(big_idx) >= 2:
    s = big_idx[1]
    e = big_idx[2] if len(big_idx) > 2 else len(batches)
    seg = batches[s:e]
    print("segment length", len(seg))
    from collections import Counter
    c = Counter()
    for b in seg:
        if b["ops"]:
            c[b["ops"][0]] += 1
    print("first op name in small batches:", c.most_common(20))
    for b in seg[:30]:
        print("  n=%4d usec=%8d first=%s" % (b["n"], b["usec"], b["ops"][0] if b["ops"] else "?"))
    print("sum usec in seg", sum(b["usec"] for b in seg))
