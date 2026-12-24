#!/usr/bin/env python3
"""W8.2 Task A: W8.1 run5 memory-series before/steady/consumption analysis."""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence"
RUN5 = EVID / "w81-20261224-device-run5"
SESSION = EVID / "w81-20261224-logs" / "w81_20261224_2102_session-run5.log"
REPACK = EVID / "w82-20261225-repack-bytes.json"
OUT = EVID / "w82-20261225-mem-analysis.json"

TAGS = [
    ("pair1_iq3s", "IQ3_S", "pair1", "IQ3_S -> IQ4_XS"),
    ("pair1_iq4xs", "IQ4_XS", "pair1", "IQ3_S -> IQ4_XS"),
    ("pair2_iq4xs", "IQ4_XS", "pair2", "IQ4_XS -> IQ3_S"),
    ("pair2_iq3s", "IQ3_S", "pair2", "IQ4_XS -> IQ3_S"),
]
# Exact nominal payload difference from the two census JSONs (decimal GB).
NOMINAL_ALL_TENSOR_DIFF_GB = (3_539_075_072 - 4_287_758_336) / 1e9
NOMINAL_FILE_DIFF_GB = (3_545_333_248 - 4_294_016_512) / 1e9


def parse_log_time(tok):
    # llama.cpp diagnostic prefix looks like hh? no: M.SSS.mmm.uuu in these logs.
    a, b, c, d = tok.split(".")
    return int(a) * 60 + int(b) + int(c) / 1000.0 + int(d) / 1_000_000.0


def parse_metrics(tag):
    p = RUN5 / ("w81_20261224_" + tag + ".metrics.txt")
    d = {}
    for line in p.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d


def main():
    session = SESSION.read_text(encoding="utf-8", errors="replace")
    repack = json.loads(REPACK.read_text(encoding="utf-8"))
    repack_diff_bytes = repack["comparison"]["repacked_total_difference_iq3s_minus_iq4xs"]
    repack_diff_gb = repack_diff_bytes / 1e9
    runs = {}
    for short, model, pair, order in TAGS:
        tag = "w81_20261224_" + short
        log = (RUN5 / (tag + ".log")).read_text(encoding="utf-8", errors="replace")
        ts = (RUN5 / (tag + "_clock_mem.tsv")).read_text().splitlines()
        rows = [(float(x.split("\t")[0]), int(x.split("\t")[1])) for x in ts[1:] if x.strip()]
        firsts = re.search(r"diffusion step: 0/160[^\n]*?(\d+\.\d+\.\d+\.\d+) I", log)
        lasts = re.search(r"diffusion step: 95/160[^\n]*?(\d+\.\d+\.\d+\.\d+) I", log)
        assert firsts and lasts
        first_sub = parse_log_time(firsts.group(1))
        last_sub = parse_log_time(lasts.group(1))
        start = float(re.search(r"SAMPLER_START tag=" + re.escape(tag) + r" uptime_s=([0-9.]+)", session).group(1))
        active_start = start + first_sub
        active_end = start + last_sub + 0.1
        active_idx = [i for i, (u, _) in enumerate(rows) if active_start <= u <= active_end]
        active = [rows[i][1] for i in active_idx]
        before = rows[0][1]
        steady = st.median(active)
        consumption_kb = before - steady
        consumption_bytes = consumption_kb * 1024
        metrics = parse_metrics(short)
        observed_min_idx = min(range(1, len(rows)), key=lambda i: rows[i][1])
        observed_min = rows[observed_min_idx][1]
        peak_kb = before - observed_min
        runs[tag] = {
            "tag": tag, "short": short, "model": model, "pair": pair, "order": order,
            "source_tsv": str((RUN5 / (tag + "_clock_mem.tsv")).relative_to(ROOT)).replace("\\", "/"),
            "n_samples": len(rows), "uptime_first_s": rows[0][0], "uptime_last_s": rows[-1][0],
            "sampler_start_uptime_s": start,
            "first_step_log_s": first_sub, "last_step_log_s": last_sub,
            "active_sample_indices": active_idx,
            "active_first_uptime_s": rows[active_idx[0]][0], "active_last_uptime_s": rows[active_idx[-1]][0],
            "active_n": len(active),
            "before_kb": before,
            "steady_kb_median": steady,
            "steady_kb_mean": st.mean(active),
            "steady_kb_min": min(active), "steady_kb_max": max(active),
            "steady_range_kb": max(active) - min(active),
            "run_consumption_kb": consumption_kb,
            "run_consumption_bytes": consumption_bytes,
            "run_consumption_gb_decimal": consumption_bytes / 1e9,
            "observed_peak_consumption_kb": peak_kb,
            "observed_peak_consumption_gb_decimal": peak_kb * 1024 / 1e9,
            "observed_min_index": observed_min_idx,
            "observed_min_uptime_s": rows[observed_min_idx][0],
            "metrics_mem_before_kb": int(metrics["mem_before_kb"]),
            "before_minus_metrics_before_kb": before - int(metrics["mem_before_kb"]),
            "metrics_mem_after_kb": int(metrics["mem_after_kb"]),
            "series": [{"uptime_s": u, "mem_available_kb": v} for u, v in rows],
        }

    pairs = {}
    for p in ("pair1", "pair2"):
        sr = [runs[t] for t in runs if runs[t]["pair"] == p and runs[t]["model"] == "IQ3_S"][0]
        xr = [runs[t] for t in runs if runs[t]["pair"] == p and runs[t]["model"] == "IQ4_XS"][0]
        diff_gb = sr["run_consumption_gb_decimal"] - xr["run_consumption_gb_decimal"]
        peak_diff_gb = sr["observed_peak_consumption_gb_decimal"] - xr["observed_peak_consumption_gb_decimal"]
        pairs[p] = {
            "order": sr["order"],
            "iq3s_tag": sr["tag"], "iq4xs_tag": xr["tag"],
            "iq3s_consumption_gb": sr["run_consumption_gb_decimal"],
            "iq4xs_consumption_gb": xr["run_consumption_gb_decimal"],
            "iq3s_minus_iq4xs_consumption_gb": diff_gb,
            "nominal_all_tensor_payload_diff_gb": NOMINAL_ALL_TENSOR_DIFF_GB,
            "observed_minus_nominal_gb": diff_gb - NOMINAL_ALL_TENSOR_DIFF_GB,
            "repack_code_expected_diff_gb": repack_diff_gb,
            "observed_minus_repack_code_expected_gb": diff_gb - repack_diff_gb,
            "candidate_A_threshold_gb": 1.5,
            "candidate_A_threshold_met": diff_gb >= 1.5,
            "observed_peak_iq3s_gb": sr["observed_peak_consumption_gb_decimal"],
            "observed_peak_iq4xs_gb": xr["observed_peak_consumption_gb_decimal"],
            "observed_peak_iq3s_minus_iq4xs_gb": peak_diff_gb,
            "steady_difference_vs_nominal_sign": "same_sign_negative" if diff_gb < 0 else "different",
        }
    diffs = [pairs[p]["iq3s_minus_iq4xs_consumption_gb"] for p in ("pair1", "pair2")]
    peak_diffs = [pairs[p]["observed_peak_iq3s_minus_iq4xs_gb"] for p in ("pair1", "pair2")]
    all_consum = [runs[t]["run_consumption_gb_decimal"] for t in runs]
    out = {
        "analysis": "W8.2 Task A: existing W8.1 run5 mem TSVs only (no device access)",
        "git_head": "2aa722eb2f6ed3ca8e36203771267156fa25a81a",
        "source_directory": str(RUN5.relative_to(ROOT)).replace("\\", "/"),
        "method": {
            "before": "first sample of each clock_mem TSV (sampled at SAMPLER_START); metrics mem_before_kb also recorded as a cross-check",
            "steady": "median of MemAvailable samples from the first diffusion step (step 0/160) through the last step (step 95/160) plus one 0.1 s allowance; this is after load+repack",
            "run_consumption": "before minus steady (kB, converted with 1024 bytes/kB and decimal GB = 1e9 bytes)",
            "peak": "before minus minimum MemAvailable in the sampled series (reference only; 1 s sampling can miss the true transient)",
            "thresholds": "nominal all-tensor payload difference -0.748683 GB; candidate-A-side difference >= +1.500 GB; candidate-B-side is near nominal",
            "tmpfs": "the 3.55 GB IQ3_S tmpfs copy was present for both arms and was not removed during these pair runs; comparisons use each run's own pre-run baseline, not absolute MemAvailable",
        },
        "runs": runs,
        "pairs": pairs,
        "summary": {
            "pair_difference_iq3s_minus_iq4xs_gb": {"pair1": diffs[0], "pair2": diffs[1]},
            "mean_pair_difference_gb": st.mean(diffs),
            "pair_difference_min_gb": min(diffs), "pair_difference_max_gb": max(diffs),
            "pairs_same_sign": (diffs[0] < 0) == (diffs[1] < 0),
            "nominal_all_tensor_payload_diff_gb": NOMINAL_ALL_TENSOR_DIFF_GB,
            "nominal_file_size_diff_gb": NOMINAL_FILE_DIFF_GB,
            "mean_difference_minus_nominal_gb": st.mean(diffs) - NOMINAL_ALL_TENSOR_DIFF_GB,
            "repack_code_expected_diff_gb": repack_diff_gb,
            "mean_difference_minus_repack_code_expected_gb": st.mean(diffs) - repack_diff_gb,
            "candidate_A_plus_1_5gb_threshold_met": any(pairs[p]["candidate_A_threshold_met"] for p in pairs),
            "mean_observed_peak_difference_gb": st.mean(peak_diffs),
            "interpretation_for_task_a": "Should be compared to -0.749 GB (nominal all-tensor payload) or -0.863 GB (code-repacked bytes). Measured pair differences are -0.491 and -0.663 GB (mean -0.577 GB): both negative, in the nominal/low-expansion direction, and far from the +1.5 GB candidate-A threshold. This is B-favoring but not an exact byte match.",
            "all_run_consumption_gb": {k: v for k, v in zip([r["short"] for r in runs.values()], all_consum)},
        },
        "unknowns": [
            "MemAvailable is whole-system memory, not an exact model allocation counter. Other buffers and memory reclamation are included in run_consumption.",
            "The 1 s sampler may miss the repack transient. The observed-peak column is retained only as a reference, not used for the frozen steady-state decision.",
            "The absolute MemAvailable is affected by the 3.55 GB IQ3_S tmpfs copy that existed during all four pair runs; it cancels only in the per-run before-minus-steady differences and not in absolute values.",
        ],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        k: {kk: vv for kk, vv in v.items() if kk not in ("series", "active_sample_indices")}
        for k, v in runs.items()
    }, indent=2))
    print(json.dumps({"pairs": pairs, "summary": out["summary"]}, indent=2))


if __name__ == "__main__":
    main()
