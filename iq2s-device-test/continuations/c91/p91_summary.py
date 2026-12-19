#!/usr/bin/env python3
"""Phase 91: summarize the speed runs (run-*/run.txt + bench.txt)."""
import os
import re
import glob

base = os.path.dirname(os.path.abspath(__file__)) + r"\logs"

for f in sorted(glob.glob(base + r"\run-*\run.txt")):
    tag = os.path.basename(os.path.dirname(f))[4:]
    txt = open(f, errors="replace").read().splitlines()
    start = next((l for l in txt if " start " in l), "")
    end = next((l for l in txt if " end " in l), "")

    def g(pat, s, d=""):
        m = re.search(pat, s)
        return m.group(1) if m else d

    bench = os.path.join(os.path.dirname(f), "bench.txt")
    ts = ""
    if os.path.exists(bench):
        for l in open(bench, errors="replace"):
            if "tg" in l and "|" in l:
                ts = l.rstrip("\n").split("|")[-2].strip()

    print("%3s ts=%-14s cap0 %s->%s cap6 %s->%s tz0 %s->%s wall %s %s" % (
        tag, ts,
        g(r"cap0max (\d+)", start), g(r"cap0max (\d+)", end),
        g(r"cap6max (\d+)", start), g(r"cap6max (\d+)", end),
        g(r"tz0 (\d+)", start), g(r"tz0 (\d+)", end),
        g(r"wall_s (\d+)", end),
        ("cur0avg " + g(r"cur0avg (\d+)", end)) if "cur0avg" in end else ""))
