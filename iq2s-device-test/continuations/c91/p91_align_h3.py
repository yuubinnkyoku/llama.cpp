#!/usr/bin/env python3
"""Align LLAMAT (decode, graph_compute) with HOSTTIMING per token in the h3 log."""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"logs\run-h3\bench.err"

cur = {"g": 0, "w": 0, "r": 0, "s": 0, "gc": 0, "n": 0}
rows = []
for line in open(path, errors="replace"):
    if "HOSTTIMING graph" in line:
        m = re.search(r"us=(-?\d+)", line); cur["g"] += int(m.group(1)); cur["n"] += 1
    elif "HOSTTIMING wait" in line:
        m = re.search(r"us=(-?\d+)", line); cur["w"] += int(m.group(1))
    elif "HOSTTIMING rpc" in line:
        m = re.search(r"us=(-?\d+)", line); cur["r"] += int(m.group(1))
    elif "HOSTTIMING sync " in line:
        m = re.search(r"us=(-?\d+)", line); cur["s"] += int(m.group(1))
    elif "LLAMAT graph_compute" in line:
        m = re.search(r"us=(-?\d+)", line); cur["gc"] = int(m.group(1))
    elif "LLAMAT decode" in line:
        m = re.search(r"us=(-?\d+)", line); cur["d"] = int(m.group(1))
        rows.append(cur); cur = {"g": 0, "w": 0, "r": 0, "s": 0, "gc": 0, "n": 0}

print("tokens", len(rows))
for label, sl in (("all", slice(None)), ("after first", slice(1, None)), ("last 64", slice(-64, None))):
    r = rows[sl]
    n = len(r)
    print("%-12s n=%3d decode=%8.1f gc=%8.1f d-gc=%8.1f | g=%7.1f w=%8.1f r=%5.1f s=%5.1f | d-(g+w)=%8.1f gc-(g+r)=%8.1f" % (
        label, n, sum(x["d"] for x in r) / n / 1000, sum(x["gc"] for x in r) / n / 1000,
        sum(x["d"] - x["gc"] for x in r) / n / 1000,
        sum(x["g"] for x in r) / n / 1000, sum(x["w"] for x in r) / n / 1000,
        sum(x["r"] for x in r) / n / 1000, sum(x["s"] for x in r) / n / 1000,
        sum(x["d"] - x["g"] - x["w"] for x in r) / n / 1000,
        sum(x["gc"] - x["g"] - x["r"] for x in r) / n / 1000))
for i in list(range(3)) + list(range(len(rows) - 3, len(rows))):
    x = rows[i]
    print(i, "d=%d gc=%d g=%d w=%d r=%d s=%d" % (x["d"], x["gc"], x["g"], x["w"], x["r"], x["s"]))
