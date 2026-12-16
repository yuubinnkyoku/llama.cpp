#!/usr/bin/env python3
"""W9: turn the DSP profile op lines into a shape table with the PMU counters next to the cycles.

One line per op looks like
  ggml-hex: HTP0 profile-op MUL_MAT|<names>|<dims>|<types>|<strides>|<kparams>|usec N cycles N start N mhz F pmu [a,b,c,d,e,f,g,h]
For a matmul the dims field is "k:n x k:m -> n:m", so the op is 2*n*m*k flops.
"""
import argparse
import re
from collections import defaultdict

LINE = re.compile(r"profile-op ([A-Z_0-9]+)\|(.*)$")
TAIL = re.compile(r"usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")
PMU = re.compile(r"pmu \[([0-9,]+)\]")
EVT = "0x3 0x111 0x100 0x105 0x240 0x256 0x7d 0x8c".split()


def parse_matmul_dims(dims):
    parts = dims.split(" x ")
    if len(parts) != 2:
        return None
    a = parts[0].split(":")
    b = parts[1].split(" -> ")[0].split(":")
    if len(a) < 2 or len(b) < 2:
        return None
    k, n, m = int(a[0]), int(a[1]), int(b[1])
    for v in a[2:]:
        n *= int(v)
    for v in b[2:]:
        m *= int(v)
    if k <= 0 or n <= 0 or m <= 0:
        return None
    return k, n, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    mm = defaultdict(lambda: {"calls": 0, "usec": 0, "cycles": 0, "pmu": [0] * 8, "flops": 0, "mmin": 0, "mmax": 0})
    other = defaultdict(lambda: {"calls": 0, "usec": 0, "cycles": 0, "pmu": [0] * 8})
    hw = []
    for line in open(args.log, "r", errors="replace"):
        if "hwinfo" in line or "new session" in line:
            hw.append(" ".join(line.split())[:200])
        m = LINE.search(line)
        if not m:
            continue
        op, rest = m.group(1), m.group(2)
        fields = rest.split("|")
        if len(fields) < 6:
            continue
        t = TAIL.search(fields[-1])
        if not t:
            continue
        usec, cycles, mhz = int(t.group(1)), int(t.group(2)), float(t.group(4))
        p = PMU.search(fields[-1])
        vals = [int(x) for x in p.group(1).split(",")] if p else [0] * 8
        if op == "MUL_MAT":
            d = parse_matmul_dims(fields[1])
            if d is None:
                continue
            key = "k=%d n=%d" % (d[0], d[1])
            e = mm[key]
            e["flops"] += 2 * d[0] * d[1] * d[2]
            e["mmin"] = d[2] if e["mmin"] == 0 else min(e["mmin"], d[2])
            e["mmax"] = max(e["mmax"], d[2])
        else:
            key = op
            e = other[key]
        e["calls"] += 1
        e["usec"] += usec
        e["cycles"] += cycles
        for i in range(8):
            e["pmu"][i] += vals[i]

    for h in hw:
        print("hw: " + h)
    print()

    tot_cycles = sum(e["cycles"] for e in other.values()) + sum(e["cycles"] for e in mm.values())
    tot_usec = sum(e["usec"] for e in other.values()) + sum(e["usec"] for e in mm.values())
    mm_usec = sum(e["usec"] for e in mm.values())
    print("ops %d, matmul %d" % (sum(e["calls"] for e in other.values()) + sum(e["calls"] for e in mm.values()),
                                 sum(e["calls"] for e in mm.values())))
    print("matmul %.1f ms of %.1f ms (%.1f%%)" % (mm_usec / 1000.0, tot_usec / 1000.0, 100.0 * mm_usec / max(tot_usec, 1)))
    print()

    order = sorted(mm.items(), key=lambda kv: -kv[1]["usec"])[: args.top]
    print("| shape | m | calls | ms | GFLOPS | flops/cycle | " + " | ".join("pmu%d %s" % (i, EVT[i]) for i in range(8)) + " |")
    print("|---|---|---|---|---|---|" + "---|" * 8)
    for key, e in order:
        g = e["flops"] / max(e["usec"] * 1e3, 1)
        print("| %s | %d-%d | %d | %.1f | %.0f | %.0f | " % (key, e["mmin"], e["mmax"], e["calls"], e["usec"] / 1000.0, g, e["flops"] / max(e["cycles"], 1))
              + " | ".join("%.2f" % (e["pmu"][i] / max(e["cycles"], 1)) for i in range(8)) + " |")
    print()
    print("per cycle ratios over the whole log (counter / DSP cycles):")
    tot = [sum(e["pmu"][i] for e in list(mm.values()) + list(other.values())) for i in range(8)]
    for i in range(8):
        print("  pmu%d %-7s total %12d  per cycle %.3f" % (i, EVT[i], tot[i], tot[i] / max(tot_cycles, 1)))
    print()
    print("top non matmul ops by time:")
    for key, e in sorted(other.items(), key=lambda kv: -kv[1]["usec"])[:6]:
        print("  %-12s calls %5d ms %8.1f cycles/op %d pmu %s" % (key, e["calls"], e["usec"] / 1000.0,
              e["cycles"] // max(e["calls"], 1), " ".join("%.2f" % (e["pmu"][i] / max(e["cycles"], 1)) for i in range(8))))


if __name__ == "__main__":
    main()
