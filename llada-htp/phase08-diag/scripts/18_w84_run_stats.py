#!/usr/bin/env python3
"""W8.4: parse one run into per-forward, bandwidth, hash and timing statistics.

The W8.1 script hard-coded a steps denominator of 160. W8.4 uses 32 for the
M=16/32/64 probe configurations, so every step callback denominator is read
from the log and sampling_total uses JSON params.steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics as st
from pathlib import Path

STEP = re.compile(r"diffusion step:\s*(\d+)/(\d+)[^\n]*?(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) [DIWE]")
TIME = re.compile(r"total time: ([0-9.]+)ms, time per step: ([0-9.]+)ms, sampling time per step: ([0-9.]+)ms")
RC = re.compile(r"^rc=(\d+)$", re.M)
REPACK_BYTES = 4_551_081_984
IQ4_TENSOR_BYTES = 4_287_758_336
IQ4_MODEL_BYTES = 4_294_016_512


def token_hash(d):
    ids = d["output_tokens"][d["n_input"]:]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def analyze(prefix: Path, expected_hash: str | None):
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
    step_token_count = len(j.get("step_tokens", []))
    steps_param = int(j["steps"])
    sampling_total = sampling_step * steps_param
    forward_total = total - sampling_total
    pf = forward_total / n_forward
    mm = STEP.findall(log)
    total_reported = sorted(set(int(x[1]) for x in mm))
    ids = [int(x[0]) for x in mm]
    ts = [int(x[2]) * 60 + int(x[3]) + int(x[4]) / 1000 + int(x[5]) / 1e6 for x in mm]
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
        "tag": prefix.name, "rc": rc, "n_input": j["n_input"], "n_forward": n_forward,
        "n_output_tokens": j["n_output_tokens"], "steps_param": steps_param,
        "block_length": j["block_length"], "algorithm": j["algorithm"], "greedy": j["greedy"],
        "early_stopped": j["early_stopped"], "first_eos_position": j.get("first_eos_position"),
        "first_eos_block": j.get("first_eos_block"),
        "prompt_input_tokens": j.get("input_tokens"),
        "hash": h, "expected_hash": expected_hash, "hash_ok": (expected_hash is None or h == expected_hash),
        "total_time_ms": total, "time_per_step_printed_ms": per_step,
        "sampling_time_per_step_printed_ms": sampling_step,
        "sampling_total_ms": sampling_total, "forward_total_ms": forward_total,
        "per_forward_aggregate_ms": pf,
        "effective_bw_gb_s_repack_bytes": REPACK_BYTES / (pf / 1000.0) / 1e9,
        "effective_bw_gb_s_tensor_bytes": IQ4_TENSOR_BYTES / (pf / 1000.0) / 1e9,
        "effective_bw_gb_s_model_bytes": IQ4_MODEL_BYTES / (pf / 1000.0) / 1e9,
        "step_timestamp_count": len(ts), "step_total_denominators_seen": total_reported,
        "step_token_count": step_token_count,
        "step_timestamp_reports_complete": len(ts) == n_forward,
        "step_ids": ids,
        "step_ids_strictly_increasing": all(ids[i] < ids[i + 1] for i in range(len(ids) - 1)),
        "step_ids_start_zero": bool(ids) and ids[0] == 0,
        "step_ids_within_declared_steps": all(0 <= i < steps_param for i in ids),
        "step_ids_missing_within_declared_steps": [i for i in range(steps_param) if i not in set(ids)],
        "step_interval_count": len(raw), "step_interval_raw_ms": {"min": min(raw), "median": st.median(raw), "max": max(raw), "mean": st.mean(raw)},
        "step_interval_adj_ms": {"min": min(adj), "median": st.median(adj), "max": max(adj), "mean": st.mean(adj)},
        "third_n": third, "first_third_mean_ms": first_mean, "last_third_mean_ms": last_mean,
        "first_last_third_mean_pct": (last_mean / first_mean - 1) * 100.0,
        "first_third_median_ms": first_med, "last_third_median_ms": last_med,
        "first_last_third_median_pct": (last_med / first_med - 1) * 100.0,
        "step_interval_adj_ms_all": adj,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--expect-hash")
    ap.add_argument("--expect-ninput", type=int)
    ap.add_argument("--min-forward", type=int, default=16)
    a = ap.parse_args()
    p = Path(a.prefix)
    x = analyze(p, a.expect_hash)
    out = p.with_name(p.name + ".stats.json")
    out.write_text(json.dumps(x, indent=2) + "\n", encoding="utf-8")
    ok = (x["rc"] == 0 and x["hash_ok"]
          and x["step_ids_strictly_increasing"] and x["step_ids_start_zero"]
          and x["step_ids_within_declared_steps"]
          and x["step_token_count"] == x["n_forward"]
          and x["step_total_denominators_seen"] == [x["steps_param"]]
          and x["n_forward"] >= a.min_forward
          and (a.expect_ninput is None or x["n_input"] == a.expect_ninput))
    print(json.dumps({"tag": x["tag"], "ok": ok, "rc": x["rc"], "n_forward": x["n_forward"],
                      "hash": x["hash"], "per_forward_ms": x["per_forward_aggregate_ms"],
                      "bw_repack_gb_s": x["effective_bw_gb_s_repack_bytes"]}, separators=(",", ":")))
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
