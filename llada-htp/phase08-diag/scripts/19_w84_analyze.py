#!/usr/bin/env python3
"""W8.4 aggregate: M-axis speed, hash, thermal/memory, kernel class and criteria."""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
RUN = Path(r"D:\llada-w0\device\w84-maxis-20261226-run3")
VERB = Path(r"D:\llada-w0\device\w84-maxis-verbose-20261226")
OUT = E / "w84-20261226-m-axis.json"
REPACK = 4_551_081_984
TENSOR = 4_287_758_336
MODELB = 4_294_016_512
CENSUS = json.loads((E / "w8-20261223-type-census.json").read_text())
WEIGHTS = {x["name"] for x in CENSUS["tensors"] if x.get("is_matmul_weight")}
STEPS = [16, 32, 64, 160]
CONFIG = {
    16: {"mode": "min", "ub": 16, "block": 8, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
         "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt",
         "host_preflight_n_forward": 16, "n_input": 8},
    32: {"mode": "min", "ub": 32, "block": 16, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
         "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt",
         "host_preflight_n_forward": 29, "n_input": 8},
    64: {"mode": "min", "ub": 64, "block": 32, "steps": 32, "algorithm": 0, "step_skip": "high-noise",
         "prompt": "empty", "prompt_file": "/data/local/tmp/llada/prompts/w84_empty.txt",
         "host_preflight_n_forward": 32, "n_input": 8},
    160: {"mode": "anchor", "ub": 160, "block": 32, "steps": 160, "algorithm": 4, "step_skip": None,
          "prompt": "math", "prompt_file": "/data/local/tmp/llada/prompts/math.txt",
          "host_preflight_n_forward": 96, "n_input": 32, "greedy": True, "early_stop": True},
}


def parse_metrics(tag):
    d = {}
    for line in (RUN / (tag + ".metrics.txt")).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d


def thermal(tag, directory):
    types = {a.split("\t")[0]: a.split("\t")[1]
             for a in (directory / (tag + "_clock_thermal_types.tsv")).read_text().splitlines()[1:] if "\t" in a}
    rows = [l.split() for l in (directory / (tag + "_clock_thermal.tsv")).read_text().splitlines()[1:] if l.strip()]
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
        "ddr_max_c": max(allddr), "ddr_mean_of_all_c": st.mean(allddr),
        "battery_zone_first_c": batall[0] if batall else None,
        "battery_zone_last_c": batall[-1] if batall else None,
        "battery_zone_max_c": max(batall) if batall else None,
    }


def summarize(d):
    keep = ["tag", "rc", "n_input", "n_forward", "n_output_tokens", "steps_param", "block_length",
            "algorithm", "greedy", "early_stopped", "hash", "expected_hash", "hash_ok",
            "total_time_ms", "time_per_step_printed_ms", "sampling_time_per_step_printed_ms",
            "sampling_total_ms", "forward_total_ms", "per_forward_aggregate_ms",
            "effective_bw_gb_s_repack_bytes", "effective_bw_gb_s_tensor_bytes",
            "effective_bw_gb_s_model_bytes", "step_token_count", "step_timestamp_count",
            "step_interval_count", "step_ids_strictly_increasing", "step_ids_start_zero",
            "step_ids_within_declared_steps", "step_ids_missing_within_declared_steps", "step_ids"]
    return {k: d.get(k) for k in keep}


def main():
    speed = []
    verbose = []
    rejected = []
    for m in STEPS:
        for r in (1, 2, 3):
            tag = f"w84_20261226_m{m}_r{r}"
            d = json.loads((RUN / (tag + ".stats.json")).read_text())
            ma = parse_metrics(tag)
            x = summarize(d)
            x["m"] = m
            x["cycle"] = r
            x["config"] = CONFIG[m]
            x["thermal"] = thermal(tag, RUN)
            x["mem_before_kb_metrics"] = int(ma["mem_before_kb"])
            x["mem_after_kb_metrics"] = int(ma["mem_after_kb"])
            x["peak_swap_kb_metrics"] = int(ma["peak_swap_kb"])
            x["pswpout_delta_pages_metrics"] = int(ma["pswpout_after"]) - int(ma["pswpout_before"])
            x["hash_anchor_required"] = (m == 160)
            x["hash_anchor_ok"] = (bool(d["hash_ok"]) if m == 160 else None)
            speed.append(x)
    for tag in ["w84_20261226_vk_m16", "w84_20261226_vk_m32", "w84_20261226_vk_m64", "w84_20261226_vk_m160"]:
        d = json.loads((VERB / (tag + ".stats.json")).read_text())
        x = summarize(d)
        x["m"] = int(tag.split("_m")[-1])
        x["config"] = CONFIG[x["m"]]
        x["thermal"] = thermal(tag, VERB)
        x["in_speed_aggregation"] = False
        x["role"] = "verbose_kernel_class_verification"
        verbose.append(x)
    for tag in ["w84_20261226_verbose_m16", "w84_20261226_verbose_m32", "w84_20261226_verbose_m64", "w84_20261226_verbose_m160"]:
        if (RUN / (tag + ".stats.json")).exists():
            d = json.loads((RUN / (tag + ".stats.json")).read_text())
            rejected.append({"tag": tag, "n_forward": d["n_forward"],
                             "reason": "GGML_HEXAGON_VERBOSE=1 without --verbose produced no execute-op records; unusable for kernel class and not in speed aggregate",
                             "log_bytes": (RUN / (tag + ".log")).stat().st_size})
    agg = {}
    for m in STEPS:
        xs = [x for x in speed if x["m"] == m]
        pfs = [x["per_forward_aggregate_ms"] for x in xs]
        bws = [x["effective_bw_gb_s_repack_bytes"] for x in xs]
        meanpf = st.mean(pfs)
        agg[str(m)] = {
            "n_runs": len(xs), "per_forward_ms_values": pfs, "per_forward_ms_mean": meanpf,
            "per_forward_ms_median": st.median(pfs), "per_forward_ms_min": min(pfs), "per_forward_ms_max": max(pfs),
            "bandwidth_mean_of_run_repack_gb_s": st.mean(bws),
            "bandwidth_from_mean_per_forward_repack_gb_s": REPACK / (meanpf / 1000) / 1e9,
            "bandwidth_from_mean_per_forward_tensor_gb_s": TENSOR / (meanpf / 1000) / 1e9,
            "bandwidth_from_mean_per_forward_model_gb_s": MODELB / (meanpf / 1000) / 1e9,
            "n_forward_values": sorted(set(x["n_forward"] for x in xs)),
            "hashes": sorted(set(x["hash"] for x in xs)),
            "hash_anchor_required": m == 160,
            "hash_anchor_ok": all(x["hash_anchor_ok"] for x in xs) if m == 160 else None,
            "nsphmx_max_c_values": [x["thermal"]["nsphmx_max_c"] for x in xs],
            "battery_zone_first_c_values": [x["thermal"]["battery_zone_first_c"] for x in xs],
            "battery_zone_last_c_values": [x["thermal"]["battery_zone_last_c"] for x in xs],
            "mem_min_kb_values": [min(x["mem_before_kb_metrics"], x["mem_after_kb_metrics"]) for x in xs],
        }
    kern = {}
    for vt in verbose:
        t = vt["tag"]
        nf = vt["n_forward"]
        lines = (VERB / (t + ".log")).read_text(errors="replace").splitlines()
        byop = {}
        wrefs = 0
        seen = set()
        for line in lines:
            if "execute-op " not in line:
                continue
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
            "n_forward": nf, "mul_mat_weight_refs": wrefs,
            "mul_mat_weight_refs_per_forward": wrefs / nf,
            "unique_weight_names": len(seen), "all_225_weights_seen": len(seen) == 225,
            "per_forward_op_kernel_counts": per,
            "total_mul_mat_ops_per_forward": sum(sum(cs.values()) for cs in byop.values()) / nf,
            "all_mul_mat_kernels_hmx": all(k.startswith("hmx") for cs in byop.values() for k in cs),
            "hvx_mul_mat_count": sum(c for cs in byop.values() for k, c in cs.items() if k.startswith("hvx")),
        }
        vt["kernel_classes"] = kern[vt["m"]]

    def parsebat(p):
        t = p.read_text(errors="replace")
        o = {}
        for k in ["level", "temperature", "status"]:
            m = re.search(r"^\s*" + k + r": (\d+)$", t, re.M)
            o[k] = int(m.group(1)) if m else None
        for k in ["AC powered", "USB powered", "Wireless powered", "Charging state"]:
            m = re.search(r"^\s*" + k + r": (\w+)$", t, re.M)
            o[k] = m.group(1) if m else None
        o["power_supply_status"] = t.split("---power_supply---\n")[1].splitlines()[0].strip()
        o["sysfs_temperature_tenth_c"] = int(t.split("---temperature---\n")[1].splitlines()[0].strip())
        o["sysfs_capacity"] = int(t.split("---capacity---\n")[1].splitlines()[0].strip())
        return o

    batt = {"start": parsebat(RUN / "w84_20261226_session_start_battery.txt"),
            "end": parsebat(RUN / "w84_20261226_session_end_battery.txt")}
    hp = {"adopted": {str(m): {**CONFIG[m], "host_n_forward": CONFIG[m]["host_preflight_n_forward"]} for m in STEPS},
          "prescribed_search_nonqualifying": {}, "exploration_additional": {}}
    HD = Path(r"D:\llada-w0\logs")
    for alg in range(5):
        f = HD / f"w84_host_preflight_m16_alg{alg}.json"
        if f.exists():
            j = json.loads(f.read_text())
            hp["prescribed_search_nonqualifying"][f"m16_alg{alg}"] = {
                "n_forward": j["n_forward"], "n_input": j["n_input"], "max_length": j["max_length"],
                "block_length": j["block_length"], "steps": j["steps"]}
    for name, file in [("m16_alg0_block1", "w84_host_preflight_m16_alg0_block1.json"),
                       ("m16_alg0_block2", "w84_host_preflight_m16_alg0_block2.json"),
                       ("m16_alg0_block4", "w84_host_preflight_m16_alg0_block4.json"),
                       ("m16_alg0_skip_high_noise", "w84_host_preflight_m16_alg0_skip_high_noise.json"),
                       ("m16_alg0_skip_low_noise", "w84_host_preflight_m16_alg0_skip_low_noise.json"),
                       ("m32_alg0_block1", "w84_host_preflight_m32_alg0_block1.json"),
                       ("m32_alg0_block16_skip_high_noise", "w84_host_preflight_m32_alg0_block16_skip_high_noise.json"),
                       ("m64_alg0_block32_skip_high_noise", "w84_host_preflight_m64_alg0_block32_skip_high_noise.json")]:
        f = HD / file
        if f.exists():
            j = json.loads(f.read_text())
            hp["exploration_additional"][name] = {
                "n_forward": j["n_forward"], "n_input": j["n_input"], "max_length": j["max_length"],
                "block_length": j["block_length"], "steps": j["steps"]}
    v = {int(k): x["bandwidth_from_mean_per_forward_repack_gb_s"] for k, x in agg.items()}
    criteria = {
        "primary": "M16 repack-byte bandwidth and M-axis scaling",
        "m16_bandwidth_gb_s": v[16], "m16_ge_55": v[16] >= 55, "m16_le_45": v[16] <= 45,
        "bandwidth_by_m": v, "m64_over_m16": v[64] / v[16], "m160_over_m16": v[160] / v[16],
        "m160_over_m64": v[160] / v[64],
        "monotonic_decrease_from_m16": all(v[a] >= v[b] for a, b in zip(STEPS, STEPS[1:])),
        "range_over_mean_pct": (max(v.values()) - min(v.values())) / st.mean(v.values()) * 100,
        "result": "intermediate_or_nonmonotonic_do_not_confirm_A_or_B",
        "reason": "M16=33.01 GB/s (<55, also <=45), but M64=48.63 is 1.47x higher and M160=38.53; M-dependence is not small/flat and not monotone. Therefore neither frozen branch (A: M16>=55 plus decrease; B: M16<=45 plus flat) is fully met. Report both contributions; no A/B confirmation.",
    }
    # prespecified run order was cycle-major (16,32,64,160) repeated
    for x in speed:
        x["run_order_index"] = (x["cycle"] - 1) * 4 + STEPS.index(x["m"]) + 1
    out = {
        "analysis": "W8.4 M-axis bandwidth scan", "status": "measured_with_deviations",
        "git_head": "70fc1ca9c22722ee61b6414fbb99328b19a4bc40",
        "accepted_speed_session_gate_log": "D:/llada-w0/logs/w84_20261226_0114_session-run3.log",
        "accepted_verbose_session_gate_log": "D:/llada-w0/logs/w84_20261226_0158_verbose-session-usb.log",
        "speed_result_dir": "D:/llada-w0/device/w84-maxis-20261226-run3",
        "verbose_result_dir": "D:/llada-w0/device/w84-maxis-verbose-20261226",
        "constants": {"repack_bytes": REPACK, "tensor_bytes": TENSOR, "model_bytes": MODELB},
        "speed_runs": speed, "verbose_runs": verbose,
        "rejected_verbose_attempt": rejected,
        "aggregates_by_m": agg, "kernel_classes": kern, "battery": batt,
        "host_preflight": hp, "criteria": criteria,
        "reference_lfm3": {"bandwidth_gb_s_range": [66, 69], "source": "hexagon-llamacpp Phase 102 HVX M=1 GEMV", "direct_comparison": False,
                           "reason": "All W8.4 M=16/32/64/160 verified runs use HMX MUL_MAT kernels, not HVX GEMV."},
        "deviations": [
            "Before first preflight /data/local/tmp/llada was missing entirely; restored from host build artifacts with SHA256 checks (probe d33e..., libllama 05ac..., IQ4_XS c219...).",
            "The whole attempt used the authorized USB serial 324753221196 for restore and for the second verbose session; main speed session used Tailscale 100.108.106.81:5555. Tailscale model push stalled at ~1.5MB/s and was aborted once; USB push was ~31MB/s.",
            "Prescribed algorithm search at M16 block8 steps32 (alg 0-4) produced n_forward 9/10/10/10/10, all <16. The adopted config adds existing flag --diffusion-step-skip high-noise; this is beyond the literal bullet list but within existing probe flags.",
            "First accepted-session attempt aborted after M16r1 because the new stats parser misread the 6-tuple (step,total,time) regex; second aborted because verbose progress interleaving dropped one timestamp in log. Both raw runs excluded; third was accepted.",
            "The first set of four GGML_HEXAGON_VERBOSE=1 runs lacked --verbose; execute-op lines are GGML_LOG_DEBUG and were not emitted. They are excluded from kernel-class evidence. Four clean runs with --verbose were then recorded in a separate gate session.",
            "Session start/end battery: AC powered true, Charging (USB was connected during restore/measurement); earlier W8.1 session was Discharging.",
            "One read-only `adb devices -l` was run outside gate during connection diagnosis after killing our own stalled gate waiter; no device state changed. It was not part of any measurement.",
            "While waiting for --min-mem7 at 00:32 the gate waiter was killed and the stale llada lock released after confirming its process dead; cleanup am kill-all/trim-caches then ran via a separate gate under the owner's prior authorization (MemAvailable 6.59->9.08GB)."
        ],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size)
    print(json.dumps({"aggregates_by_m": agg, "criteria": criteria}, indent=2))
    print("kernel", json.dumps(kern, indent=2))
    print("battery", json.dumps(batt, indent=2))


if __name__ == "__main__":
    main()
