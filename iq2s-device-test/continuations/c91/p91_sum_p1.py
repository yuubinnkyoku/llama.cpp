#!/usr/bin/env python3
"""Phase 91 p1 profile: split prompt and decode, sum op and batch usec.

The p1 log has 126 OPBATCH lines:
  prompt: 11 batches (1,10,1,1,2048,64,1,9,1,1,1926)
  decode: 23 x (1,10,1,1,1518)
"""
import re
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else r"logs\prof-p1\cli.err"
lines = open(path, errors="replace").read().splitlines()

op_re = re.compile(r"profile-op (.*)\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")
batch_re = re.compile(r"profile-op OPBATCH\|----\|n-ops (\d+)\|.*\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")

ops = []
batches = []
cur = None
for l in lines:
    m = batch_re.search(l)
    if m:
        cur = {"n": int(m.group(1)), "usec": int(m.group(2)), "cyc": int(m.group(3)), "start": int(m.group(4)), "mhz": float(m.group(5)), "ops": []}
        batches.append(cur)
        continue
    m = op_re.search(l)
    if m and cur is not None:
        cur["ops"].append((m.group(1), int(m.group(2)), float(m.group(5))))

prompt = batches[:11]
decode = batches[11:]
print("prompt batches", len(prompt), "decode batches", len(decode))
print("decode n histogram", Counter(b["n"] for b in decode))
tot = sum(b["usec"] for b in decode)
print("decode batch usec total", tot, " per token %.1f us" % (tot / 23))
op = sum(o[1] for b in decode for o in b["ops"])
print("decode op-line usec total", op, " per token %.1f us" % (op / 23), " ratio %.3f" % (op / tot))
print("prompt batch sum", sum(b["usec"] for b in prompt), "prompt op sum", sum(o[1] for b in prompt for o in b["ops"]))
print("decode batch n->sum:")
for n in sorted(set(b["n"] for b in decode)):
    s = sum(b["usec"] for b in decode if b["n"] == n)
    c = sum(1 for b in decode if b["n"] == n)
    print("   n=%5d count=%3d sum=%10d avg=%10.1f" % (n, c, s, s / c))
print("decode mhz values:", Counter(round(b["mhz"]) for b in decode).most_common(8))
print("prompt mhz values:", Counter(round(b["mhz"]) for b in prompt).most_common(5))
# top op types by usec in decode
c = Counter()
for b in decode:
    for o in b["ops"]:
        t = o[0].split("|")[0]
        c[t] += o[1]
print("top op types by usec (decode):")
for k, v in c.most_common(10):
    print("   %-22s %10d" % (k, v))
# ops per token
print("decode op lines per token %.1f" % (sum(len(b["ops"]) for b in decode) / 23))
