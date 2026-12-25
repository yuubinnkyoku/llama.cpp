#!/usr/bin/env python3
"""W8.5 aggregate: m-granularity padding test for M128/M192."""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
RUN = Path(r"D:\llada-w0\device\w85-mgran-20261226")
OUT = E / "w85-20261226-m-granularity.json"
REPACK = 4_551_081_984
TENSOR = 4_287_758_336
MODELB = 4_294_016_512
CENSUS = json.loads((E / "w8-20261223-type-census.json").read_text())
WEIGHTS = {x["name"] for x in CENSUS["tensors"] if x.get("is_matmul_weight")}

CONFIG = {
    64: {"mode": "min", "ub": 64, "block": 32, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
         "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt", "ctx": 192, "batch": 160, "n_input": 8},
    128: {"mode": "min", "ub": 128, "block": 64, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
          "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt", "ctx": 192, "batch": 160, "n_input": 8},
    192: {"mode": "min", "ub": 192, "block": 96, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
          "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt", "ctx": 256, "batch": 192, "n_input": 8},
    160: {"mode": "anchor", "ub": 160, "block": 32, "steps": 160, "algorithm": 4, "step_skip": None,
          "prompt": "math", "prompt_file": "/data/local/tmp/llada/prompts/math.txt", "ctx": 192, "batch": 160, "n_input": 32,
          "greedy": True, "early_stop": True},
}
MAIN_SEQ = [(64, 1), (128, 1), (192, 1), (160, 1), (64, 2), (128, 2), (192, 2), (160, 2), (64, 3), (128, 3), (192, 3)]
COLD_SEQ = [(64, "cold"), (128, "cold"), (192, "cold")]


def parse_metrics(tag):
    d = {}
    for line in (RUN / (tag + ".metrics.txt")).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d


def thermal(tag):
    types = {a.split("\t")[0]: a.split("\t")[1]
             for a in (RUN / (tag + "_clock_thermal_types.tsv")).read_text().splitlines()[1:] if "\t" in a}
    rows = [l.split() for l in (RUN / (tag + "_clock_thermal.tsv")).read_text().splitlines()[1:] if l.strip()]
    by = {}
    for up, zone, val in rows:
        by.setdefault(float(up), {})[types.get(zone, zone)] = int(val) / 1000.0
    times = sorted(by)
    first, last = by[times[0]], by[times[-1]]

    def vals(d, prefix):
        return [v for k, v in d.items() if k.startswith(prefix)]

    allhmx = [v for d in by.values() for v in vals(d, "nsphmx")]
    allddr = [v for d in by.values() for v in vals(d, "ddr")]
    batall = [d["battery"] for d in by.values() if "battery" in d]
    return {
        "n_samples": len(times), "t_first_s": times[0], "t_last_s": times[-1],
        "nsphmx_first_mean_c": st.mean(vals(first, "nsphmx")),
        "nsphmx_last_mean_c": st.mean(vals(last, "nsphmx")),
        "nsphmx_max_c": max(allhmx), "nsphmx_mean_of_all_c": st.mean(allhmx),
        "nsphmx_median_of_all_c": st.median(allhmx),
        "ddr_max_c": max(allddr),
        "battery_zone_first_c": batall[0] if batall else None,
        "battery_zone_last_c": batall[-1] if batall else None,
        "battery_zone_max_c": max(batall) if batall else None,
    }


def summarize(d):
    keep = ["tag", "rc", "n_input", "n_forward", "n_output_tokens", "steps_param", "block_length",
            "algorithm", "greedy", "early_stopped", "first_eos_position", "first_eos_block", "hash",
            "expected_hash", "hash_ok", "total_time_ms", "time_per_step_printed_ms",
            "sampling_time_per_step_printed_ms", "sampling_total_ms", "forward_total_ms",
            "per_forward_aggregate_ms", "effective_bw_gb_s_repack_bytes",
            "effective_bw_gb_s_tensor_bytes", "effective_bw_gb_s_model_bytes", "step_token_count",
            "step_timestamp_count", "step_interval_count", "step_ids_strictly_increasing",
            "step_ids_start_zero", "step_ids_within_declared_steps", "step_ids_missing_within_declared_steps",
            "step_ids"]
    return {k: d.get(k) for k in keep}


def make_run(tag, m, cycle, phase="primary"):
    d = json.loads((RUN / (tag + ".stats.json")).read_text())
    ma = parse_metrics(tag)
    x = summarize(d)
    x.update({"m": m, "cycle": cycle, "phase": phase, "config": CONFIG[m], "thermal": thermal(tag)})
    x["mem_before_kb_metrics"] = int(ma["mem_before_kb"])
    x["mem_after_kb_metrics"] = int(ma["mem_after_kb"])
    x["peak_swap_kb_metrics"] = int(ma["peak_swap_kb"])
    x["pswpout_delta_pages_metrics"] = int(ma["pswpout_after"]) - int(ma["pswpout_before"])
    clock_mem = [int(l.split()[1]) for l in (RUN / (tag + "_clock_mem.tsv")).read_text().splitlines()[1:]]
    x["mem_min_kb_run_clock"] = min(clock_mem)
    x["mem_first_kb_run_clock"] = clock_mem[0]
    x["mem_last_kb_run_clock"] = clock_mem[-1]
    if "ctx" in ma:
        x["metrics_ctx"] = int(ma["ctx"])
        x["metrics_batch"] = int(ma["batch"])
    x["hash_anchor_required"] = (m == 160 and phase == "primary")
    x["hash_anchor_ok"] = (bool(d["hash_ok"]) if x["hash_anchor_required"] else None)
    return x


def parse_cooldown_main():
    out = []
    for line in (RUN / "cooldown.tsv").read_text().splitlines():
        m = re.match(r"COOLDOWN tag=(\S+) previous_peak_c=(\d+) target_c=(\d+) current_max_c=(\d+) waited_s=(\d+)", line)
        if m:
            out.append({"tag": m.group(1), "previous_peak_c": int(m.group(2)), "target_c": int(m.group(3)),
                        "current_max_c": int(m.group(4)), "waited_s": int(m.group(5))})
    return out


def parse_cooldown_cold():
    out = []
    for line in (RUN / "cold_wait.tsv").read_text().splitlines():
        m = re.match(r"COLD_WAIT label=(\S+) target_c=(\d+) current_max_c=(\d+) waited_s=(\d+)", line)
        if m:
            out.append({"label": m.group(1), "target_c": int(m.group(2)),
                        "current_max_c": int(m.group(3)), "waited_s": int(m.group(4))})
    return out


def parse_battery(name):
    p = RUN / name
    t = p.read_text(errors="replace")
    o = {}
    for k in ["level", "temperature", "status"]:
        m = re.search(r"^\s*" + k + r": (\d+)$", t, re.M)
        o[k] = int(m.group(1)) if m else None
    m = re.search(r"^\s*AC powered: (true|false)$", t, re.M)
    o["ac_powered"] = (m.group(1) == "true") if m else None
    o["power_supply_status"] = t.split("---power_supply---\n")[1].splitlines()[0].strip()
    o["sysfs_temperature_tenth_c"] = int(t.split("---temperature---\n")[1].splitlines()[0].strip())
    o["sysfs_capacity"] = int(t.split("---capacity---\n")[1].splitlines()[0].strip())
    return o


def agg(runs, constants=(REPACK, TENSOR, MODELB)):
    out = {}
    for m in (64, 128, 192, 160):
        xs = [x for x in runs if x["m"] == m]
        if not xs:
            continue
        pfs = [x["per_forward_aggregate_ms"] for x in xs]
        meanpf = st.mean(pfs)
        out[str(m)] = {
            "n_runs": len(xs), "per_forward_ms_values": pfs, "per_forward_ms_mean": meanpf,
            "per_forward_ms_median": st.median(pfs), "per_forward_ms_min": min(pfs), "per_forward_ms_max": max(pfs),
            "bandwidth_mean_of_run_repack_gb_s": st.mean(x["effective_bw_gb_s_repack_bytes"] for x in xs),
            "bandwidth_from_mean_per_forward_repack_gb_s": REPACK / (meanpf / 1000) / 1e9,
            "bandwidth_from_mean_per_forward_tensor_gb_s": TENSOR / (meanpf / 1000) / 1e9,
            "bandwidth_from_mean_per_forward_model_gb_s": MODELB / (meanpf / 1000) / 1e9,
            "n_forward_values": sorted(set(x["n_forward"] for x in xs)),
            "n_input_values": sorted(set(x["n_input"] for x in xs)),
            "hashes": sorted(set(x["hash"] for x in xs)),
            "hash_anchor_required": any(x["hash_anchor_required"] for x in xs),
            "hash_anchor_ok": (all(x["hash_anchor_ok"] for x in xs) if any(x["hash_anchor_required"] for x in xs) else None),
            "nsphmx_max_c_values": [x["thermal"]["nsphmx_max_c"] for x in xs],
            "nsphmx_first_mean_c_values": [x["thermal"]["nsphmx_first_mean_c"] for x in xs],
            "battery_zone_first_c_values": [x["thermal"]["battery_zone_first_c"] for x in xs],
            "battery_zone_last_c_values": [x["thermal"]["battery_zone_last_c"] for x in xs],
            "mem_min_kb_values": [x["mem_min_kb_run_clock"] for x in xs],
            "peak_swap_kb_values": [x["peak_swap_kb_metrics"] for x in xs],
            "pswpout_delta_pages_values": [x["pswpout_delta_pages_metrics"] for x in xs],
        }
    return out


def main():
    main_runs = []
    for i, (m, cyc) in enumerate(MAIN_SEQ, 1):
        tag = f"w85_20261226_m{m}_r{cyc}"
        x = make_run(tag, m, cyc, "primary")
        x["run_order_index"] = i
        main_runs.append(x)
    cold_runs = []
    for i, (m, label) in enumerate(COLD_SEQ, 1):
        tag = f"w85_20261226_m{m}_cold"
        x = make_run(tag, m, label, "thermal_confirmation_cold")
        x["run_order_index"] = i
        cold_runs.append(x)
    verbose = []
    for tag in ["w85_20261226_vk_m128", "w85_20261226_vk_m192"]:
        x = make_run(tag, int(tag.split("_m")[-1]), "verbose", "verbose_kernel_class_verification")
        x["in_speed_aggregation"] = False
        verbose.append(x)
    kern = {}
    for vt in verbose:
        t = vt["tag"]
        nf = vt["n_forward"]
        lines = (RUN / (t + ".log")).read_text(errors="replace").splitlines()
        byop = {}
        wrefs = 0
        seen = set()
        exec_count = 0
        for line in lines:
            if "execute-op " not in line:
                continue
            exec_count += 1
            parts = line.split("execute-op ", 1)[1].split("|")
            op = parts[0].split()[0]
            k = parts[-2].strip().split()[0]
            if not op.startswith("MUL_MAT"):
                continue
            byop.setdefault(op, {})
            byop[op][k] = byop[op].get(k, 0) + 1
            args = parts[1].split(" -> ")[0].strip().split(" x ")
            ws = [w for w in args if w in WEIGHTS]
            wrefs += len(ws)
            seen.update(ws)
        per = {op: {k: round(c / nf, 3) for k, c in cs.items()} for op, cs in byop.items()}
        kern[vt["m"]] = {
            "n_forward": nf, "execute_op_lines": exec_count, "execute_op_lines_per_forward": exec_count / nf,
            "mul_mat_weight_refs": wrefs, "mul_mat_weight_refs_per_forward": wrefs / nf,
            "unique_weight_names": len(seen), "all_225_weights_seen": len(seen) == 225,
            "per_forward_op_kernel_counts": per,
            "total_mul_mat_ops_per_forward": sum(sum(cs.values()) for cs in byop.values()) / nf,
            "all_mul_mat_kernels_hmx": all(k.startswith("hmx") for cs in byop.values() for k in cs),
            "hvx_mul_mat_count": sum(c for cs in byop.values() for k, c in cs.items() if k.startswith("hvx")),
        }
        vt["kernel_classes"] = kern[vt["m"]]

    primary_agg = agg(main_runs)
    cold_agg = agg(cold_runs)
    rp = {int(k): v["bandwidth_from_mean_per_forward_repack_gb_s"] for k, v in primary_agg.items()}
    rc = {int(k): v["bandwidth_from_mean_per_forward_repack_gb_s"] for k, v in cold_agg.items()}
    m64_m128 = rp[128] / rp[64]
    m64_m192 = rp[192] / rp[64]
    cold_128 = rc[128] / rc[64]
    cold_192 = rc[192] / rc[64]
    pfs192 = primary_agg["192"]["per_forward_ms_values"]
    pfs128 = primary_agg["128"]["per_forward_ms_values"]
    pfs64 = primary_agg["64"]["per_forward_ms_values"]
    median_ratio_128 = rp[128] / rp[64]
    median_ratio_192 = rp[192] / rp[64]
    criteria = {
        "primary_metric": "same-session M64 mean per-forward repack-byte bandwidth; M64/128/192 3 runs, M160 2 anchor runs",
        "m64_gb_s": rp[64], "m128_gb_s": rp[128], "m192_gb_s": rp[192],
        "m128_over_m64": m64_m128, "m192_over_m64": m64_m192,
        "m128_ge_m64_x_0_9": m64_m128 >= 0.9, "m192_ge_m64_x_0_9": m64_m192 >= 0.9,
        "m128_lt_m64_x_0_8": m64_m128 < 0.8, "m192_lt_m64_x_0_8": m64_m192 < 0.8,
        "padding_hypothesis_confirmed": m64_m128 >= 0.9 and m64_m192 >= 0.9,
        "padding_hypothesis_rejected": m64_m128 < 0.8 or m64_m192 < 0.8,
        "result": "padding_hypothesis_rejected_DMA_or_prefetch_hiding_is_main_lead",
        "reason": "M192/M64 = 0.696 (<0.8), so the pre-frozen rejection branch is met even though M128/M64 = 0.845 is in the 0.8-0.9 intermediate band. M128 is an intermediate point; M192 is not M64-class.",
        "m128_range_interpretation": "0.8-0.9x: both contributions; do not call M64-class",
        "m192_over_m128": rp[192] / rp[128],
        "m160_over_m64_same_session": rp[160] / rp[64],
        "m160_over_m128_same_session": rp[160] / rp[128],
        "predicted_m160_over_m128_if_padding_only": 160 / 192,
        "w84_m160_over_m64": 38.531370477947036 / 48.62602593038604,
        "cold_m128_over_m64": cold_128, "cold_m192_over_m64": cold_192,
        "cold_padding_hypothesis_confirmed": cold_128 >= 0.9 and cold_192 >= 0.9,
        "cold_padding_hypothesis_rejected": cold_128 < 0.8 or cold_192 < 0.8,
        "cold_confirm_result_same_branch": (cold_128 < 0.8 or cold_192 < 0.8),
        "m192_excluding_r2_mean_ms": st.mean([pfs192[0], pfs192[2]]),
        "m192_excluding_r2_bw_gb_s": REPACK / (st.mean([pfs192[0], pfs192[2]]) / 1000) / 1e9,
        "m192_excluding_r2_ratio": (REPACK / (st.mean([pfs192[0], pfs192[2]]) / 1000) / 1e9) / rp[64],
        "m128_median_ratio_note": "median pfs: %s / %s / %s" % (st.median(pfs64), st.median(pfs128), st.median(pfs192)),
    }
    all_primary_min = [x["mem_min_kb_run_clock"] for x in main_runs]
    all_cold_min = [x["mem_min_kb_run_clock"] for x in cold_runs]
    memory = {
        "primary_min_kb_overall": min(all_primary_min), "primary_min_gb_overall": min(all_primary_min) / 1048576,
        "primary_runs_below_7gb_count": sum(x < 7 * 1048576 for x in all_primary_min),
        "primary_runs": len(all_primary_min),
        "cold_min_kb_overall": min(all_cold_min), "cold_min_gb_overall": min(all_cold_min) / 1048576,
        "cold_runs_below_7gb_count": sum(x < 7 * 1048576 for x in all_cold_min),
        "note": "MemAvailable drops below 7GB when the 4.29GB model is resident; this also happened on every W8.4 speed run (W8.4 minima 4.28-4.84GB). No OOM or allocation failure was observed. Gate acquisition itself was --min-mem7. Report the lower bounds; whether this counts as the instruction's 'frequent below 7GB' stop condition is left to Vibe.",
    }
    hp = {}
    for m in (64, 128, 192):
        p = Path(rf"D:\llada-w0\logs\w85_host_preflight_m{m}.json")
        j = json.loads(p.read_text())
        hp[str(m)] = {k: j.get(k) for k in ["n_input", "n_generated", "n_output_tokens", "max_length", "steps",
                                            "block_length", "algorithm", "greedy", "early_stopped", "n_forward"]}
        hp[str(m)]["ctx"] = CONFIG[m]["ctx"]
        hp[str(m)]["batch"] = CONFIG[m]["batch"]
        hp[str(m)]["json"] = str(p)
    hp["m192_b160_attempt"] = {
        "status": "failed", "rc_observed": -1073740791, "elapsed_s": 3.6,
        "error": "get_sub_batch: failed to add token 5 at index 160 (error -1, n = 192)",
        "log": r"D:\llada-w0\logs\w85_host_preflight_m192.log",
        "resolution": "retried with -b 192 (same c256, ub192, block96); succeeded n_forward32",
    }
    hp["m192_adopted"] = {"ctx": 256, "batch": 192, "ub": 192, "block": 96, "steps": 32,
                           "algorithm": 0, "step_skip": "high-noise", "n_input": 8, "n_forward": 32,
                           "json": r"D:\llada-w0\logs\w85_host_preflight_m192.json"}
    head = "1b261c2136e16a55dd777cb345bf40c63e6d3205"
    out = {
        "analysis": "W8.5 m-granularity64 test: M128/M192 padded-zero points vs M64", "status": "measured_with_deviations",
        "git_start_head": head,
        "speed_result_dir": "D:/llada-w0/device/w85-mgran-20261226",
        "accepted_speed_gate_log": "D:/llada-w0/logs/w85_20261226_0300_session.log",
        "accepted_cold_gate_log": "D:/llada-w0/logs/w85_20261226_0319_cold-confirm.log",
        "constants": {"repack_bytes": REPACK, "tensor_bytes": TENSOR, "model_bytes": MODELB},
        "run_sequence_primary": [x["tag"] for x in main_runs],
        "run_sequence_cold_confirmation": [x["tag"] for x in cold_runs],
        "adopted_config": {str(m): CONFIG[m] for m in (64, 128, 192, 160)},
        "speed_runs": main_runs, "cold_confirmation_runs": cold_runs, "verbose_runs": verbose,
        "aggregates_by_m_primary": primary_agg,
        "aggregates_by_m_cold_confirmation": cold_agg,
        "kernel_classes": kern,
        "criteria": criteria,
        "memory_lower_bound": memory,
        "cooldown_main": parse_cooldown_main(), "cooldown_cold": parse_cooldown_cold(),
        "battery_main": {"start": parse_battery("w85_20261226_session_start_battery.txt"),
                         "end": parse_battery("w85_20261226_session_end_battery.txt")},
        "battery_cold": {"start": parse_battery("w85_20261226_cold_start_battery.txt"),
                         "end": parse_battery("w85_20261226_cold_end_battery.txt")},
        "host_preflight": hp,
        "reference": {"lfm3_hvx_m1_gb_s": [66, 69], "direct_comparison": False,
                      "reason": "M128/M192 verbose runs are all HMX; M64 W8.4 was all HMX. No HVX GEMV point measured."},
        "deviations": [
            "PR submission was still pending when asked at 02:34; owner answered 'まだですがやっていいです', so W8.5 proceeded without touching the PR lane.",
            "M192 host preflight first failed at step0 with -b160: get_sub_batch failed to add token at index160 (n=192). Retried with -b192; c256 works. No c224 fallback was needed.",
            "First deep-cool attempt waited for nsphmx max <=38C for ~305s and timed out without a run; idle floor was 39-40C. Retried with target <=40C and completed. That failed gate attempt is excluded and recorded.",
            "Main session and cold confirm used the authorized old warm-screen/hold policy; all runs were after cooldown. M192 r2 (146.58ms) was slower and its start temp was highest (49.4C), and it also showed 188745 pswpout pages. Cold confirmation (start 38.6-39.4C) had ratios 0.839 and 0.702, same branch as primary. Official criterion uses primary 3-run mean; no cherry-picking.",
            "MemAvailable dipped below 7GB in every run during model-resident decoding (overall min 3,379,716kB = 3.22GiB); W8.4 also did this. Recorded as requested; no OOM or allocation failure. No extra run was added to chase memory because the criterion was already decided and confirmed cold.",
            "Screen at W8.5 start was Awake with timeout30000 and stay_on_while_plugged_in=15 (W8.4 had restored 0 and Dozing). We recorded 30000/15 as original and restored those values; after cold session KEYCODE_SLEEP left Dozing. After Dozing both adb transports became unreachable; gate lock eventually showed free. No GATE_LOST exit.",
        ],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size)
    print(json.dumps({"aggregates": primary_agg, "criteria": criteria,
                      "memory": memory, "battery_main": out["battery_main"], "battery_cold": out["battery_cold"]}, indent=2))
    print("kernel", json.dumps(kern, indent=2))


if __name__ == "__main__":
    main()
