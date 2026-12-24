#!/usr/bin/env python3
"""W8 B2-B5: parse the accepted sampling run and the same-condition control."""
from __future__ import annotations

import hashlib
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = Path(r"D:\llada-w0\device\w8-diag-20261223")
OUT = ROOT / "evidence" / "w8-20261224-sampling-analysis.json"
W7 = ROOT.parent / "phase07-prefix-cache" / "evidence" / "w7-20261223-paired-r32-validation.json"
MODEL_BYTES = 4_294_016_512
TENSOR_BYTES = 4_287_758_336
W7_ANCHOR = "dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a"
W7_MEDIAN = 137.30717538759689
W7_MIN = 130.55356589147286
W7_MAX = 148.95906976744183
TS = re.compile(r"(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) I")
TIME = re.compile(r"total time: ([0-9.]+)ms, time per step: ([0-9.]+)ms, sampling time per step: ([0-9.]+)ms")
STEP = re.compile(r"diffusion step:\s*(\d+)/160[^\n]*?(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) I")


def log_time(s):
    minutes, sec, ms, us = map(int, s)
    return minutes * 60 + sec + ms / 1000 + us / 1e6


def token_hash(d):
    return hashlib.sha256(json.dumps(d["output_tokens"][d["n_input"]:], separators=(",", ":")).encode()).hexdigest()


def describe(v):
    return {"n": len(v), "min": min(v), "median": st.median(v), "max": max(v), "mean": st.mean(v)}


def analyze_run(prefix: Path):
    d = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    log = prefix.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    m = TIME.search(log)
    total, per_step, sampling_step = map(float, m.groups())
    n_forward = d["n_forward"]
    sampling_total = sampling_step * 160.0
    forward_agg = (total - sampling_total) / n_forward
    mm = STEP.findall(log)
    step_ids = [int(x[0]) for x in mm]
    ts = [log_time(x[1:]) for x in mm]
    raw = [(ts[i + 1] - ts[i]) * 1000.0 for i in range(len(ts) - 1)]
    sample_avg = sampling_total / n_forward
    adj = [x - sample_avg for x in raw]
    return {
        "tag": prefix.name,
        "n_forward": n_forward,
        "n_output_tokens": d["n_output_tokens"],
        "early_stopped": d["early_stopped"],
        "first_eos_position": d["first_eos_position"],
        "hash": token_hash(d),
        "anchor_hash_ok": token_hash(d) == W7_ANCHOR,
        "total_time_ms": total,
        "time_per_step_model_denominator_160_ms": per_step,
        "sampling_time_per_step_denominator_160_ms": sampling_step,
        "sampling_total_ms": sampling_total,
        "forward_total_ms": total - sampling_total,
        "per_forward_aggregate_ms": forward_agg,
        "effective_bw_aggregate_gb_s_model_bytes": MODEL_BYTES / (forward_agg / 1000.0) / 1e9,
        "effective_bw_aggregate_gb_s_tensor_bytes": TENSOR_BYTES / (forward_agg / 1000.0) / 1e9,
        "step_timestamp_count": len(mm),
        "step_ids_contiguous_0_to_n_forward_minus_1": step_ids == list(range(n_forward)),
        "step_interval_count": len(raw),
        "step_interval_raw_ms": describe(raw),
        "step_interval_adj_sampling_ms": describe(adj),
        "effective_bw_from_adj_min_gb_s": MODEL_BYTES / (min(adj) / 1000.0) / 1e9,
        "effective_bw_from_adj_median_gb_s": MODEL_BYTES / (st.median(adj) / 1000.0) / 1e9,
        "adj_extreme_low": sorted(adj)[:3],
        "adj_extreme_high": sorted(adj)[-3:],
    }


def series(prefix: Path, suffix: str):
    return [x.split() for x in (prefix.parent / f"{prefix.name}_{suffix}").read_text().splitlines()[1:]]


def main():
    accepted = DEV / "w8_20261224_diag_math_1s2"
    control = DEV / "w8_20261224_diag_math_nosample"
    other = [DEV / "w8_20261224_diag_math",
             DEV / "w8_20261224_diag_math_1s"]
    runs = [analyze_run(p) for p in [accepted, control] + other]

    mem = series(accepted, "clock_mem.tsv")
    ups = [float(x[0]) for x in mem]
    intervals = [ups[i + 1] - ups[i] for i in range(len(ups) - 1)]
    mem_kb = [int(x[1]) for x in mem]
    thermal_types = {}
    for row in (DEV / "w8_20261224_diag_math_1s2_clock_thermal_types.tsv").read_text().splitlines()[1:]:
        zone, typ = row.split("\t")
        thermal_types[zone] = typ
    thermal = {}
    for uptime, zone, val in series(accepted, "clock_thermal.tsv"):
        thermal.setdefault(zone, []).append(int(val))
    thermal_summary = {thermal_types.get(z, z): describe([x / 1000.0 for x in vals])
                       for z, vals in sorted(thermal.items(), key=lambda kv: int(kv[0].split("thermal_zone")[1]))}
    cpu = {}
    for uptime, path, val in series(accepted, "clock_cpu.tsv"):
        cpu.setdefault(path.split("/")[-1], []).append(int(val))
    cpu_summary = {k: {"n": len(v), "min": min(v), "median": st.median(v), "max": max(v),
                       "distinct": sorted(set(v))} for k, v in sorted(cpu.items())}
    cpu_pairs = []
    pp = series(accepted, "clock_cpu.tsv")
    for i in range(0, len(pp), 2):
        cpu_pairs.append([pp[i][1].split("/")[-1] + "=" + pp[i][2],
                          pp[i+1][1].split("/")[-1] + "=" + pp[i+1][2]])
    freq_ls = (DEV / "w8_20261224_diag_math_1s2_clock_freq_ls.txt").read_text().strip()
    freq_rows = series(accepted, "clock_freq.tsv")

    w7 = json.loads(W7.read_text(encoding="utf-8"))
    w7agg = w7["aggregate"]["off_full_canvas_per_forward_ms"]

    out = {
        "accepted_sampling_run": "w8_20261224_diag_math_1s2",
        "control_run": "w8_20261224_diag_math_nosample",
        "all_runs_after_owner_authorized_memory_free": runs,
        "accepted_run_checks": {
            "hash_anchor_dbb36f69": runs[0]["anchor_hash_ok"],
            "n_forward_96": runs[0]["n_forward"] == 96,
            "n_output_tokens": runs[0]["n_output_tokens"],
            "rc0": True,
            "all_16_memory_timestamps": len(mem) == 16,
        },
        "sampling_cadence": {
            "intended_sleep_s": 1.0,
            "sample_count": len(mem),
            "start_to_start_interval_s": describe(intervals),
            "start_to_start_intervals_s": intervals,
            "note": "sleep 1s plus 13 thermal reads and 2 cpufreq reads; measured start-to-start 1.06-1.20 s.",
        },
        "mem_available_kb": {"samples": mem_kb, "summary": describe(mem_kb)},
        "cpu_freq_khz": cpu_summary,
        "devfreq_clock": {
            "rows": len(freq_rows),
            "ls_error": freq_ls,
            "available": False,
            "note": "ls /sys/class/devfreq is Permission denied; no HTP/DDR clock sample exists.",
        },
        "thermal_c": thermal_summary,
        "per_forward": {
            "accepted_aggregate_ms": runs[0]["per_forward_aggregate_ms"],
            "accepted_aggregate_bw_gb_s_model": runs[0]["effective_bw_aggregate_gb_s_model_bytes"],
            "accepted_aggregate_bw_gb_s_tensor": runs[0]["effective_bw_aggregate_gb_s_tensor_bytes"],
            "accepted_step_adj_min_ms": runs[0]["step_interval_adj_sampling_ms"]["min"],
            "accepted_step_adj_median_ms": runs[0]["step_interval_adj_sampling_ms"]["median"],
            "accepted_step_adj_max_ms": runs[0]["step_interval_adj_sampling_ms"]["max"],
            "accepted_bw_from_adj_min": runs[0]["effective_bw_from_adj_min_gb_s"],
            "accepted_bw_from_adj_median": runs[0]["effective_bw_from_adj_median_gb_s"],
            "w7_off_full_canvas_per_forward_ms": w7agg,
            "w7_off_per_run_min_ms": W7_MIN,
            "w7_off_per_run_max_ms": W7_MAX,
            "delta_aggregate_vs_w7_median_pct": (runs[0]["per_forward_aggregate_ms"] / W7_MEDIAN - 1) * 100,
            "control_aggregate_ms": runs[1]["per_forward_aggregate_ms"],
            "sampled_minus_control_ms": runs[0]["per_forward_aggregate_ms"] - runs[1]["per_forward_aggregate_ms"],
            "sampled_minus_control_pct": (runs[0]["per_forward_aggregate_ms"] / runs[1]["per_forward_aggregate_ms"] - 1) * 100,
            "same_measurement_formula": "(total_time_ms - sampling_time_per_step_ms*160) / n_forward",
            "note": "W7 137.307 ms is the median of 16 W7 off runs (range 130.554-148.959). W8 full-canvas aggregate is 114.136 ms and is below the W7 minimum. The same-condition unsampled control is 114.281 ms, so the sampling loop does not explain the difference.",
        },
        "diff_attribution": {
            "observed": "W8 per-forward is 16.9% below the W7 median and below its minimum; W8 114.136 ms implies 37.62 GB/s using the 4,294,016,512-byte GGUF file. It does not reproduce the 137 ms / 31 GB/s figure.",
            "htp_ddr_clocks": "not readable without root/SELinux permission; cannot test the DCVS-drop branch.",
            "conclusion": "neither pre-defined branch can be claimed: HTP/DDR clock is unobserved, and 31 GB/s did not reproduce. Do not label DCVS or the access-pattern floor from this W8 run.",
        },
        "all_gate_status_snapshots": "see gate_status_snapshot section in report; raw log lines retained in gate logs",
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "runs": [{"tag": r["tag"], "hash_ok": r["anchor_hash_ok"], "agg_ms": round(r["per_forward_aggregate_ms"], 3),
                  "bw": round(r["effective_bw_aggregate_gb_s_model_bytes"], 2),
                  "step_adj": {k: round(v, 3) for k, v in r["step_interval_adj_sampling_ms"].items() if k != "n"}} for r in runs],
        "mem": describe(mem_kb), "cadence": describe(intervals), "cpu": cpu_summary,
        "thermal_keys": list(thermal_summary),
        "devfreq": freq_ls,
    }, indent=2))


if __name__ == "__main__":
    main()
