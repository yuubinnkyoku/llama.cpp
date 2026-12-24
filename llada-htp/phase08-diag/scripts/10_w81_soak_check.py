#!/usr/bin/env python3
"""W8.1 heat-soak stop check: spread of the last three per-forward values."""
import json
import statistics as st
import sys

if len(sys.argv) != 4:
    raise SystemExit("usage: 10_w81_soak_check.py PF_N2 PF_N1 PF_N")

v = [float(x) for x in sys.argv[1:]]
mean = st.mean(v)
spread = (max(v) - min(v)) / mean * 100.0
out = {"last3_per_forward_ms": v, "mean_ms": mean, "min_ms": min(v), "max_ms": max(v),
       "relative_spread_pct": spread, "threshold_pct": 2.0, "stop": spread <= 2.0}
print(json.dumps(out, separators=(",", ":")))
raise SystemExit(0 if out["stop"] else 1)
