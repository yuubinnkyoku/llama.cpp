#!/usr/bin/env python3
"""W8: turn the DSP profile op lines of an Oasis run into a shape table.

One line per op looks like
  ggml-hex: HTP0 profile-op MUL_MAT|<names>|<dims>|<types>|<strides>|<kparams>|usec N cycles N ...
For a matmul the dims field is "k:n x k:m -> n:m": the weight is [k, n], the activation [k, m],
so the op is n rows times m tokens over k elements, which is 2*n*m*k flops.
"""
import argparse
import re
from collections import defaultdict

LINE = re.compile(r"profile-op ([A-Z_0-9]+)\|(.*)$")
TAIL = re.compile(r"usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")


def parse_matmul_dims(dims):
    # "k:n[:b:b] x k:m[:b:b] -> ...". A frame window lands in ne2 and ne3, so both sides are
    # folded into the effective row and token counts.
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
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    mm = defaultdict(lambda: {"calls": 0, "usec": 0, "cycles": 0, "mhz": []})
    other = defaultdict(lambda: {"calls": 0, "usec": 0, "cycles": 0})
    per_log = []
    clock_mhz = []

    for path in args.logs:
        windows = []
        for line in open(path, "r", errors="replace"):
            m = LINE.search(line)
            if not m:
                if line.startswith("window "):
                    windows.append(" ".join(line.split()))
                continue
            op, rest = m.group(1), m.group(2)
            fields = rest.split("|")
            if len(fields) < 6:
                continue
            dims = fields[1]
            t = TAIL.search(fields[-1])
            if not t:
                continue
            usec, cycles, mhz = int(t.group(1)), int(t.group(2)), float(t.group(4))
            clock_mhz.append(mhz)
            if op == "MUL_MAT":
                shape = parse_matmul_dims(dims)
                if shape is None:
                    continue
                e = mm[shape]
                e["calls"] += 1
                e["usec"] += usec
                e["cycles"] += cycles
                e["mhz"].append(mhz)
            else:
                e = other[op]
                e["calls"] += 1
                e["usec"] += usec
                e["cycles"] += cycles
        per_log.append((path, windows))

    for path, windows in per_log:
        print("== %s" % path)
        for w in windows:
            print("   %s" % w)

    total_usec = sum(e["usec"] for e in mm.values())
    total_other = sum(e["usec"] for e in other.values())
    total_calls = sum(e["calls"] for e in mm.values())
    print("\n== matmul totals: %d calls, %.1f ms on the DSP, %d usec per call" %
          (total_calls, total_usec / 1000.0, total_usec // max(1, total_calls)))
    print("== non matmul DSP ops: %d calls, %.1f ms" % (sum(e["calls"] for e in other.values()), total_other / 1000.0))
    if clock_mhz:
        clock_mhz.sort()
        print("== DSP clock from the op lines: median %.0f MHz, min %.0f, max %.0f (%d ops)" %
              (clock_mhz[len(clock_mhz) // 2], clock_mhz[0], clock_mhz[-1], len(clock_mhz)))

    rows = []
    for (k, n, m), e in mm.items():
        flops = 2.0 * n * m * k * e["calls"]
        usec = e["usec"]
        gflops = flops / (usec * 1e3) if usec else 0.0
        flops_per_cycle = flops / e["cycles"] if e["cycles"] else 0.0
        wbytes = k * n * 4.0 * e["calls"]
        abytes = k * m * 4.0 * e["calls"]
        wrate = wbytes / (usec * 1e3) if usec else 0.0    # GB/s
        trate = (wbytes + abytes) / (usec * 1e3) if usec else 0.0
        rows.append({
            "k": k, "n": n, "m": m, "calls": e["calls"], "usec": usec,
            "share": 100.0 * usec / total_usec if total_usec else 0.0,
            "gflops": gflops, "fpc": flops_per_cycle,
            "wrate": wrate, "trate": trate,
        })
    rows.sort(key=lambda r: -r["usec"])

    print("\n== shapes by DSP time, top %d" % args.top)
    print("| rank | k | n | m | calls | DSP ms | share % | GFLOPS | flop/cyc | weight GB/s | traffic GB/s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows[:args.top], 1):
        print("| %d | %d | %d | %d | %d | %.1f | %.1f | %.0f | %.1f | %.2f | %.2f |" % (
            i, r["k"], r["n"], r["m"], r["calls"], r["usec"] / 1000.0, r["share"],
            r["gflops"], r["fpc"], r["wrate"], r["trate"]))

    # group by (k, n), the weight shape, which is what a kernel sees per call
    byw = defaultdict(lambda: {"calls": 0, "usec": 0})
    for r in rows:
        e = byw[(r["k"], r["n"])]
        e["calls"] += r["calls"]
        e["usec"] += r["usec"]
    print("\n== weight shapes (k x n) by DSP time, top %d" % args.top)
    print("| rank | k | n | calls | DSP ms | share % |")
    print("|---|---|---|---|---|---|")
    for i, ((k, n), e) in enumerate(sorted(byw.items(), key=lambda kv: -kv[1]["usec"])[:args.top], 1):
        print("| %d | %d | %d | %d | %.1f | %.1f |" % (
            i, k, n, e["calls"], e["usec"] / 1000.0, 100.0 * e["usec"] / total_usec if total_usec else 0.0))

    print("\n== other DSP ops by time, top 10")
    print("| op | calls | DSP ms |")
    print("|---|---|---|")
    for op, e in sorted(other.items(), key=lambda kv: -kv[1]["usec"])[:10]:
        print("| %s | %d | %.1f |" % (op, e["calls"], e["usec"] / 1000.0))

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("k,n,m,calls,usec,gflops,flops_per_cycle,weight_gbs,traffic_gbs\n")
            for r in rows:
                f.write("%d,%d,%d,%d,%d,%.1f,%.2f,%.3f,%.3f\n" % (
                    r["k"], r["n"], r["m"], r["calls"], r["usec"], r["gflops"], r["fpc"],
                    r["wrate"], r["trate"]))
        print("\ncsv %s" % args.csv)


if __name__ == "__main__":
    main()
