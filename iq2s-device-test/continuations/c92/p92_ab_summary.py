#!/usr/bin/env python3
"""Phase 92: summarize the tbo perf A/B logs (ab_<shape>_<off|on><round>.log)."""
import glob
import os
import re
import statistics


def one(path):
    t = open(path, errors="replace").read()
    t = re.sub(r"\x1b\[[0-9;]*m", "", t)
    m = re.search(r"([0-9.]+) us/run", t)
    if not m:
        return None
    return float(m.group(1)), 0.0


base = os.path.dirname(os.path.abspath(__file__)) + r"\logs"
shapes = {}
for f in sorted(glob.glob(base + r"\ab_*.log")):
    name = os.path.basename(f)[3:-4]  # strip ab_ and .log
    mm = re.match(r"(.*)_(off|on)(\d+)$", name)
    if not mm:
        continue
    shape = mm.group(1)
    val = one(f)
    if val:
        shapes.setdefault(shape, {"off": [], "on": []})[mm.group(2)].append(val)

print("%-26s %14s %14s %8s %10s" % ("shape", "off(us) med", "on(us) med", "on/off", "off/on"))
for shape, d in shapes.items():
    o = statistics.median(x[0] for x in d["off"])
    n = statistics.median(x[0] for x in d["on"])
    print("%-26s %14.2f %14.2f %8.3f %8.3f" % (shape, o, n, n / o, o / n))
    print("    off:", [round(x[0], 1) for x in d["off"]], " on:", [round(x[0], 1) for x in d["on"]])
