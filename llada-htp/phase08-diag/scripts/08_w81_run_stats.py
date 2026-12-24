#!/usr/bin/env python3
"""W8.1: parse one IQ3_S/IQ4_XS diagnostic run into per-forward and timing stats."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics as st
from pathlib import Path

STEP = re.compile(r"diffusion step:\s*(\d+)/160[^\n]*?(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) I")
TIME = re.compile(r"total time: ([0-9.]+)ms, time per step: ([0-9.]+)ms, sampling time per step: ([0-9.]+)ms")
RC = re.compile(r"^rc=(\d+)$", re.M)


def token_hash(d):
    ids = d["output_tokens"][d["n_input"]:]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def analyze(prefix: Path, model_bytes: int, tensor_bytes: int, expected_hash: str | None = None):
    j = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    log = prefix.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    metric = prefix.with_suffix(".metrics.txt").read_text(encoding="utf-8", errors="replace")
    mr = RC.search(metric)
    rc = int(mr.group(1)) if mr else None
    m = TIME.search(log)
    if not m:
        raise RuntimeError(f"no total-time line in {prefix}.log")
    total, per_step, sampling_step = map(float, m.groups())
    n_forward = int(j["n_forward"])
    sampling_total = sampling_step * 160.0
    forward_total = total - sampling_total
    pf = forward_total / n_forward
    mm = STEP.findall(log)
    ids = [int(x[0]) for x in mm]
    ts = [int(b) * 60 + int(c) + int(d) / 1000 + int(e) / 1e6 for a, b, c, d, e in mm]
    raw = [(ts[i + 1] - ts[i]) * 1000.0 for i in range(len(ts) - 1)]
    avg_sampling = sampling_total / n_forward
    adj = [x - avg_sampling for x in raw]
    third = len(adj) // 3
    first_mean = st.mean(adj[:third])
    last_mean = st.mean(adj[-third:])
    first_med = st.median(adj[:third])
    last_med = st.median(adj[-third:])
    h = token_hash(j)
    return {
        "tag": prefix.name,
        "rc": rc,
        "n_forward": n_forward,
        "n_output_tokens": j["n_output_tokens"],
        "early_stopped": j["early_stopped"],
        "first_eos_position": j.get("first_eos_position"),
        "first_eos_block": j.get("first_eos_block"),
        "hash": h,
        "expected_hash": expected_hash,
        "hash_ok": (expected_hash is None or h == expected_hash),
        "total_time_ms": total,
        "time_per_step_printed_ms": per_step,
        "sampling_time_per_step_printed_ms": sampling_step,
        "sampling_total_ms": sampling_total,
        "forward_total_ms": forward_total,
        "per_forward_aggregate_ms": pf,
        "effective_bw_gb_s_model_bytes": model_bytes / (pf / 1000.0) / 1e9,
        "effective_bw_gb_s_tensor_bytes": tensor_bytes / (pf / 1000.0) / 1e9,
        "step_timestamp_count": len(ts),
        "step_ids_contiguous": ids == list(range(n_forward)),
        "step_interval_count": len(raw),
        "step_interval_raw_ms": {"min": min(raw), "median": st.median(raw), "max": max(raw), "mean": st.mean(raw)},
        "step_interval_adj_ms": {"min": min(adj), "median": st.median(adj), "max": max(adj), "mean": st.mean(adj)},
        "third_n": third,
        "first_third_mean_ms": first_mean,
        "last_third_mean_ms": last_mean,
        "first_last_third_mean_pct": (last_mean / first_mean - 1) * 100.0,
        "first_third_median_ms": first_med,
        "last_third_median_ms": last_med,
        "first_last_third_median_pct": (last_med / first_med - 1) * 100.0,
        "step_interval_adj_ms_all": adj,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--model-bytes", type=int, default=3545333248)
    ap.add_argument("--tensor-bytes", type=int, default=3539075072)
    ap.add_argument("--expect-hash")
    a = ap.parse_args()
    p = Path(a.prefix)
    x = analyze(p, a.model_bytes, a.tensor_bytes, a.expect_hash)
    out = p.with_name(p.name + ".stats.json")
    out.write_text(json.dumps(x, indent=2) + "\n", encoding="utf-8")
    ok = x["rc"] == 0 and x["hash_ok"] and x["step_ids_contiguous"] and x["step_interval_count"] == x["n_forward"] - 1
    print(json.dumps({"tag": x["tag"], "ok": ok, "rc": x["rc"], "n_forward": x["n_forward"],
                      "hash": x["hash"], "per_forward_ms": x["per_forward_aggregate_ms"],
                      "first_last_third_mean_pct": x["first_last_third_mean_pct"]}, separators=(",", ":")))
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
