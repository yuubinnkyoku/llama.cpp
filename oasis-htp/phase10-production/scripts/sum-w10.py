#!/usr/bin/env python3
"""W10 summary: per window ms/forward for the two qf32 runs against the W7 table, plus the clock,
memory and temperature spread from the on device samplers. Reads the gate logs, writes text only.
"""
import os
import re
import statistics as st
import sys
from pathlib import Path

# W7 production run, 5227b6d7d, shared buffer, f32 weights, 05:46 to 06:37.
W7 = {1: 1538.3, 2: 2628.7, 3: 3487.1, 4: 4393.6, 5: 5291.0, 6: 6145.5, 7: 6924.2}
W7_TOTAL = 3040.8

WIN = re.compile(r"^window f(\d\d) T=(\d\d) 100 forwards\s+([\d.]+) ms total\s+([\d.]+) ms/forward")


def windows(path):
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = WIN.match(line.strip())
        if m:
            out[int(m.group(1))] = float(m.group(4))
    return out


def samples(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    for line in p.read_text(errors="replace").splitlines():
        if "bt=" not in line:
            continue
        d = dict(kv.split("=", 1) for kv in line.split() if "=" in kv)
        rows.append(d)
    return rows


def num(rows, key):
    vals = []
    for r in rows:
        v = r.get(key)
        if v and v.lstrip("-").isdigit() and int(v) > 0:
            vals.append(int(v))
    return vals


def med(rows, key):
    v = num(rows, key)
    return int(st.median(v)) if v else 0


def main():
    tags = sys.argv[1:] or ["w10a", "w10b"]
    base = Path(os.environ.get("W10_DIR", "/d/tmp/oasis-w10"))
    arms = {}
    for t in tags:
        log = base / f"{t}.log"
        if not log.exists():
            print(f"{t}: no log at {log}")
            continue
        arms[t] = windows(log)
        print(f"{t}: windows {sorted(arms[t])}")
    print()
    head = "| frame | T | W7 | " + " | ".join(tags) + " | " + " | ".join(f"{t}/W7" for t in tags) + " |"
    print(head)
    print("|" + "---|" * (3 + 2 * len(tags)))
    tot = {t: 0.0 for t in tags}
    for f in sorted(set(W7) & set().union(*[set(v) for v in arms.values()])):
        cells = []
        for t in tags:
            cells.append(f"{arms[t].get(f, 0):.1f}")
        ratios = []
        for t in tags:
            v = arms[t].get(f, 0)
            ratios.append(f"{W7[f] / v:.3f}" if v else "-")
            tot[t] += v * 100 / 1000.0
        print(f"| f{f:02d} | {f + 1} | {W7[f]:.1f} | " + " | ".join(cells) + " | " + " | ".join(ratios) + " |")
    print()
    for t in tags:
        print(f"{t}: DiT total {tot[t]:.1f} s, against W7 {W7_TOTAL:.1f} s, ratio {W7_TOTAL / tot[t]:.3f}")
    if len(tags) == 2:
        a, b = tags
        pair = [(arms[a][f] + arms[b][f]) / 2 for f in sorted(set(arms[a]) & set(arms[b]))]
        if pair:
            print(f"pair median per window: " + " ".join(
                f"f{f:02d} {W7[f] / v:.3f}" for f, v in zip(sorted(set(arms[a]) & set(arms[b])), pair)))
            print(f"pair total {sum(pair) / 1000 * 100:.1f} s, ratio {W7_TOTAL / (sum(pair) / 1000 * 100):.3f}")
    print()
    for t in tags:
        s = base / f"sample-{'a' if t.endswith('a') else 'b'}.txt"
        rows = samples(s)
        if not rows:
            print(f"{t}: no sampler rows at {s}")
            continue
        print(f"{t}: samples {len(rows)} span {rows[0].get('0', '')} {rows[0].get('bt')} .. {rows[-1].get('bt')}")
        print(f"   clock median MHz cpu0 {med(rows, 'f0') / 1000:.0f} cpu6 {med(rows, 'f6') / 1000:.0f} cpu7 {med(rows, 'f7') / 1000:.0f}")
        ma = num(rows, "ma")
        if ma:
            print(f"   MemAvailable min {min(ma) / 1048576:.2f} GB median {int(st.median(ma)) / 1048576:.2f} GB")
        # the battery node reports tenths of C, the thermal zones millidegrees
        for k, name, div in (("bt", "battery C", 10.0), ("skin", "skin C", 1000.0), ("nspv", "nsp hvx C", 1000.0)):
            v = num(rows, k)
            if v:
                print(f"   {name} min {min(v) / div:.1f} max {max(v) / div:.1f} median {st.median(v) / div:.1f}")
        sw = num(rows, "swap")
        print(f"   VmSwap max {max(sw) if sw else 0} kB, samples without cli pid {sum(1 for r in rows if not r.get('cli'))}")


if __name__ == "__main__":
    main()
