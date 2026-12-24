#!/usr/bin/env python3
"""W8.1: aggregate accepted run5 pairs, clean heat soak, thermal, battery and memory."""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

WT = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0")
ROOT = WT / "llada-htp" / "phase08-diag"
EVID = ROOT / "evidence"
DEV = Path(r"D:\llada-w0\device\w81-iq3s-20261224-run5")
OUT = EVID / "w81-20261224-session-analysis.json"

IQ3_TENSOR_BYTES = 3_539_075_072
IQ4_TENSOR_BYTES = 4_287_758_336
IQ3_MODEL_BYTES = 3_545_333_248
IQ4_MODEL_BYTES = 4_294_016_512
W8_PF = 114.13572916666665
W8_BW = 37.62201848055541
PAIR_TAGS = ["w81_20261224_pair1_iq3s", "w81_20261224_pair1_iq4xs",
             "w81_20261224_pair2_iq4xs", "w81_20261224_pair2_iq3s"]


def read_metric(tag):
    d = {}
    for line in (DEV / (tag + ".metrics.txt")).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d


def read_thermal(tag):
    types = dict(l.split("\t", 1) for l in (DEV / (tag + "_clock_thermal_types.tsv")).read_text().splitlines()[1:] if "\t" in l)
    rows = [l.split("\t") for l in (DEV / (tag + "_clock_thermal.tsv")).read_text().splitlines()[1:] if l.strip()]
    grp = {}
    for up, zone, val in rows:
        grp.setdefault(types.get(zone, zone), []).append(int(val) / 1000.0)
    hmx = [x for k, v in grp.items() if k.startswith("nsphmx") for x in v]
    hvx = [x for k, v in grp.items() if k.startswith("nsphvx") for x in v]
    ddr = grp.get("ddr", [])
    bat = grp.get("battery", [])
    mem = [int(l.split()[1]) for l in (DEV / (tag + "_clock_mem.tsv")).read_text().splitlines()[1:] if l.strip()]
    return {
        "n_thermal_samples": len(hmx) // 4,
        "nsphmx_mean_c": st.mean(hmx), "nsphmx_median_c": st.median(hmx), "nsphmx_max_c": max(hmx),
        "nsphvx_mean_c": st.mean(hvx), "nsphvx_max_c": max(hvx),
        "ddr_mean_c": st.mean(ddr), "ddr_max_c": max(ddr),
        "battery_zone_mean_c": st.mean(bat), "battery_zone_max_c": max(bat),
        "mem_min_kb": min(mem), "mem_median_kb": st.median(mem), "mem_first_kb": mem[0], "mem_last_kb": mem[-1],
    }


def parse_battery(path):
    t = path.read_text(errors="replace")
    values = {}
    for k in ("level", "temperature", "status"):
        m = re.search(rf"^\s*{k}: (\d+)$", t, re.M)
        if m:
            values[k] = int(m.group(1))
    for k in ("AC powered", "USB powered", "Wireless powered", "Charging state"):
        m = re.search(rf"^\s*{k}: (\w+)$", t, re.M)
        if m:
            values[k] = m.group(1)
    try:
        values["power_supply_status"] = t.split("---power_supply---\n")[1].splitlines()[0].strip()
        values["sysfs_temperature_tenth_c"] = int(t.split("---temperature---\n")[1].splitlines()[0].strip())
        values["capacity"] = int(t.split("---capacity---\n")[1].splitlines()[0].strip())
    except Exception:
        pass
    return values


def compact_stats(tag):
    d = json.loads((DEV / (tag + ".stats.json")).read_text())
    m = read_metric(tag)
    therm = read_thermal(tag)
    return {
        "tag": tag,
        "model": "IQ3_S" if "iq3s" in tag else "IQ4_XS",
        "rc": d["rc"], "n_forward": d["n_forward"], "n_output_tokens": d["n_output_tokens"],
        "hash": d["hash"], "hash_ok": d["hash_ok"],
        "total_time_ms": d["total_time_ms"], "sampling_total_ms": d["sampling_total_ms"],
        "per_forward_aggregate_ms": d["per_forward_aggregate_ms"],
        "effective_bw_gb_s_model_bytes": d["effective_bw_gb_s_model_bytes"],
        "effective_bw_gb_s_tensor_bytes": d["effective_bw_gb_s_tensor_bytes"],
        "step_interval_adj_ms": d["step_interval_adj_ms"],
        "first_third_mean_ms": d["first_third_mean_ms"], "last_third_mean_ms": d["last_third_mean_ms"],
        "first_last_third_mean_pct": d["first_last_third_mean_pct"],
        "first_last_third_median_pct": d["first_last_third_median_pct"],
        "wall_ms": int(m.get("wall_ms", 0)),
        "peak_swap_kb": int(m.get("peak_swap_kb", 0)),
        "pswpout_delta_pages": int(m.get("pswpout_after", 0)) - int(m.get("pswpout_before", 0)),
        "swapfree_delta_kb": int(m.get("swapfree_after_kb", 0)) - int(m.get("swapfree_before_kb", 0)),
        **therm,
    }


def main():
    soak_tags = [f"w81_20261224_soak{i:02d}_iq4xs" for i in range(1, 13)]
    all_tags = PAIR_TAGS + soak_tags
    stats = {t: compact_stats(t) for t in all_tags}
    all_ok = all(s["rc"] == 0 and s["hash_ok"] and s["n_forward"] == 96 for s in stats.values())
    assert all_ok

    s_runs = [stats[t] for t in PAIR_TAGS if "iq3s" in t]
    x_runs = [stats[t] for t in PAIR_TAGS if "iq4xs" in t]
    pair_results = []
    for i in (0, 1):
        pair = PAIR_TAGS[i * 2:i * 2 + 2]
        ss = stats[pair[0]] if "iq3s" in pair[0] else stats[pair[1]]
        xx = stats[pair[1]] if "iq3s" in pair[0] else stats[pair[0]]
        bw_s = IQ3_TENSOR_BYTES / (ss["per_forward_aggregate_ms"] / 1000.0) / 1e9
        bw_x = IQ4_TENSOR_BYTES / (xx["per_forward_aggregate_ms"] / 1000.0) / 1e9
        bw_s_m = IQ3_MODEL_BYTES / (ss["per_forward_aggregate_ms"] / 1000.0) / 1e9
        bw_x_m = IQ4_MODEL_BYTES / (xx["per_forward_aggregate_ms"] / 1000.0) / 1e9
        pair_results.append({
            "pair": i + 1, "order": pair, "iq3s_tag": ss["tag"], "iq4xs_tag": xx["tag"],
            "iq3s_per_forward_ms": ss["per_forward_aggregate_ms"], "iq4xs_per_forward_ms": xx["per_forward_aggregate_ms"],
            "iq3s_effective_bw_tensor_gb_s": bw_s, "iq4xs_effective_bw_tensor_gb_s": bw_x,
            "bandwidth_ratio_tensor_bytes": bw_s / bw_x,
            "bandwidth_ratio_model_bytes": bw_s_m / bw_x_m,
        })
    mean_s = st.mean(s["per_forward_aggregate_ms"] for s in s_runs)
    mean_x = st.mean(s["per_forward_aggregate_ms"] for s in x_runs)
    bw_s_mean = IQ3_TENSOR_BYTES / (mean_s / 1000.0) / 1e9
    bw_x_mean = IQ4_TENSOR_BYTES / (mean_x / 1000.0) / 1e9
    ratio_mean = bw_s_mean / bw_x_mean
    ratio_geo = (pair_results[0]["bandwidth_ratio_tensor_bytes"] * pair_results[1]["bandwidth_ratio_tensor_bytes"]) ** 0.5

    soak = [stats[t] for t in soak_tags]
    pf = [s["per_forward_aggregate_ms"] for s in soak]
    deltas = [pf[i + 1] - pf[i] for i in range(len(pf) - 1)]
    stop = json.loads((DEV / "soak_stop_decision.json").read_text())
    start_batt = parse_battery(DEV / "w81_20261224_session_start_battery.txt")
    end_batt = parse_battery(DEV / "w81_20261224_session_end_battery.txt")
    soak_swap_deltas = [s["pswpout_delta_pages"] for s in soak]
    soak_peak_swaps = [s["peak_swap_kb"] for s in soak]
    cadence = []
    for tag in all_tags:
        rows = (DEV / (tag + "_clock_mem.tsv")).read_text().splitlines()[1:]
        ups = [float(x.split()[0]) for x in rows]
        cadence.extend(u - ups[i - 1] for i, u in enumerate(ups) if i > 0)

    out = {
        "accepted_session": "w81-iq3s-20261224-run5",
        "accepted_session_gate_log": r"D:\llada-w0\logs\w81_20261224_2102_session-run5.log",
        "accepted_session_started": "2026-12-24T21:02:35+09:00",
        "accepted_session_finished": "2026-12-24T21:23:06+09:00",
        "all_16_runs_ok": all_ok,
        "run_count": len(stats),
        "runs": stats,
        "pair_results": pair_results,
        "linearity": {
            "mean_iq3s_per_forward_ms": mean_s, "mean_iq4xs_per_forward_ms": mean_x,
            "mean_iq3s_effective_bw_tensor_gb_s": bw_s_mean,
            "mean_iq4xs_effective_bw_tensor_gb_s": bw_x_mean,
            "bandwidth_ratio_mean_of_arm_means_tensor_bytes": ratio_mean,
            "bandwidth_ratio_geomean_of_2_pairs_tensor_bytes": ratio_geo,
            "model_bytes_ratio_iq3s_over_iq4xs": IQ3_MODEL_BYTES / IQ4_MODEL_BYTES,
            "tensor_bytes_ratio_iq3s_over_iq4xs": IQ3_TENSOR_BYTES / IQ4_TENSOR_BYTES,
            "classification": "below_0.7" if ratio_mean < 0.7 else ("0.7_to_0.9" if ratio_mean < 0.9 else "at_least_0.9"),
            "note": "Actual tensor payload bytes are used for effective bandwidth. File-byte ratio is in the per-pair rows and is practically identical. The pair order was S->X then X->S.",
        },
        "heat_soak": {
            "run_count": len(soak), "order": soak_tags,
            "per_forward_ms": pf,
            "deltas_ms": deltas,
            "strict_monotonic_increasing": all(d > 0 for d in deltas),
            "increase_steps": sum(d > 0 for d in deltas), "decrease_steps": sum(d < 0 for d in deltas),
            "first_8_mean_ms": st.mean(pf[:8]), "last_4_mean_ms": st.mean(pf[8:]),
            "first_8_to_last_4_pct": (st.mean(pf[8:]) / st.mean(pf[:8]) - 1) * 100,
            "first_to_last_pct": (pf[-1] / pf[0] - 1) * 100,
            "min_ms": min(pf), "median_ms": st.median(pf), "max_ms": max(pf),
            "above_130ms": [x > 130 for x in pf],
            "final3": stop["last3_per_forward_ms"], "final3_relative_spread_pct": stop["relative_spread_pct"],
            "stop_rule": "last3 (max-min)/mean <= 2%, checked only after 12 runs; max20",
            "stopped_at": stop.get("run", 12), "stop": stop.get("stop", False),
            "vs_W8_accepted_114_136ms_pct": (st.median(pf) / W8_PF - 1) * 100,
            "vs_W7_off_median_137_307ms_pct": (st.median(pf) / 137.30717538759689 - 1) * 100,
            "temp_series": {"nsphmx_mean_c": [s["nsphmx_mean_c"] for s in soak],
                             "nsphmx_median_c": [s["nsphmx_median_c"] for s in soak],
                             "nsphmx_max_c": [s["nsphmx_max_c"] for s in soak],
                             "ddr_mean_c": [s["ddr_mean_c"] for s in soak],
                             "battery_zone_mean_c": [s["battery_zone_mean_c"] for s in soak]},
            "max_temp_ranges": {
                "nsphmx": [min(s["nsphmx_max_c"] for s in soak), max(s["nsphmx_max_c"] for s in soak)],
                "nsphvx": [min(s["nsphvx_max_c"] for s in soak), max(s["nsphvx_max_c"] for s in soak)],
                "ddr": [min(s["ddr_max_c"] for s in soak), max(s["ddr_max_c"] for s in soak)],
            },
            "swap": {
                "after_pair_tmpfs_removed": True,
                "pswpout_deltas_pages": soak_swap_deltas, "peak_swap_kb": soak_peak_swaps,
                "any_swap_activity_beyond_4_pages": any(x > 4 for x in soak_swap_deltas) or any(x > 0 for x in soak_peak_swaps),
            },
        },
        "battery": {"session_start": start_batt, "session_end": end_batt},
        "memory": {
            "soak_min_available_kb": min(s["mem_min_kb"] for s in soak),
            "soak_min_available_gb_decimal": min(s["mem_min_kb"] for s in soak) / 1e6,
            "soak_first_mem_available_kb": soak[0]["mem_first_kb"],
            "soak_median_available_kb": st.median([s["mem_median_kb"] for s in soak]),
        },
        "sampling_cadence_s": {"n_intervals": len(cadence), "min": min(cadence), "median": st.median(cadence),
                                "max": max(cadence), "mean": st.mean(cadence),
                                "note": "sleep 1s plus 13 thermal reads + 2 cpufreq reads per sample; actual start-to-start interval."},
        "sanity": {
            "all_pair_iq4xs_hash_dbb": all(s["hash_ok"] for s in x_runs),
            "num_iq4xs_anchor_runs": len(x_runs) + len(soak),
            "iq3s_hash": s_runs[0]["hash"], "all_iq3s_same_no_anchor": len({s["hash"] for s in s_runs}) == 1,
            "all_runs_n_forward_96": all(s["n_forward"] == 96 for s in stats.values()),
            "all_hashes_ok": all(s["hash_ok"] for s in stats.values()),
            "all_rc0": all(s["rc"] == 0 for s in stats.values()),
        },
        "notes": {
            "run4_not_accepted": "A prior complete session (run4) kept the 3.55GB IQ3_S tmpfs file resident through the IQ4_XS soak, causing heavy swap use. It showed 137.4->150.2 ms; it led to run5 deleting tmpfs after pair. Run5 is the accepted all-in-one session and its soak has no swap.",
            "monotonicity": "Strictly monotone rise is false: 5 up and 6 down steps. A jump at soak09 (141.11->150.79) leads to a 3-run plateau of 149.6-150.3 ms (0.448% spread). Overall first8 mean 142.508 -> last4 mean 150.059 (+5.30%). This supports high-temperature plateau but should not be called strictly monotonic.",
            "thermal_sensor": "Mean nsphmx temperature does not rise (79.2 -> 75.8 C across soak); battery thermal zone rises 43.0 ->46.0 C. HTP/DDR clocks remain unreadable. The causal temperature-throttle interpretation still lacks frequency-level proof.",
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pair": out["pair_results"], "linearity": out["linearity"], "heat": {k: out["heat_soak"][k] for k in
          ["per_forward_ms", "strict_monotonic_increasing", "increase_steps", "decrease_steps", "first_8_mean_ms",
           "last_4_mean_ms", "first_8_to_last_4_pct", "final3", "final3_relative_spread_pct", "stopped_at"]},
        "battery": out["battery"], "memory": out["memory"], "sanity": out["sanity"],
    }, indent=2))


if __name__ == "__main__":
    main()
