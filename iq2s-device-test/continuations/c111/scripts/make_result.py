"""Build lfm3-c111-result.json from the c111 logs (A1 windows + B1 analysis)."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path.cwd()
LOGS = HERE / "logs"
OUT = HERE / "lfm3-c111-result.json"

WINDOWS = [("initial", "a1"), ("time", "a1-time"), ("ac", "a1-ac")]
WINDOW_LABEL = {"initial": "initial (no intervention)",
                "time": "time-of-day intervention 1",
                "ac": "AC-power-maintained intervention 1"}


def parse_pre_env(text):
    lines = text.splitlines()
    d = {}
    m = re.search(r"load average: ([\d.]+), ([\d.]+), ([\d.]+)", text)
    if m:
        d["loadavg"] = [float(x) for x in m.groups()]
    m = re.search(r"^(\d+\.\d+) (\d+\.\d+)\s*$", text, re.M)
    if m:
        d["uptime_s"] = float(m.group(1))
        d["uptime_idle_s"] = float(m.group(2))
    m = re.search(r"MemAvailable:\s+(\d+) kB", text)
    if m:
        d["mem_available_kb"] = int(m.group(1))
    m = re.search(r"SwapFree:\s+(\d+) kB", text)
    if m:
        d["swap_free_kb"] = int(m.group(1))
    m = re.search(r"pswpout (\d+)", text)
    if m:
        d["pswpout"] = int(m.group(1))
    d["ac_powered"] = "AC powered: true" in text
    m = re.search(r"^\s+level: (\d+)", text, re.M)
    if m:
        d["battery_level"] = int(m.group(1))
    m = re.search(r"^\s+temperature: (\d+)", text, re.M)
    if m:
        d["battery_temp_dc"] = int(m.group(1))
    m = re.search(r"^cap0 (\d+)", text, re.M)
    if m:
        d["cap0_khz"] = int(m.group(1))
    m = re.search(r"^tz0 (\d+)", text, re.M)
    if m:
        d["tz0_mc"] = int(m.group(1))
    tail = text.strip().splitlines()[-1].strip()
    if tail.isdigit():
        d["tzmax_mc"] = int(tail)
    # top RSS holders
    holders = []
    for line in lines:
        p = line.split()
        if len(p) == 3 and p[0].isdigit() and p[1].isdigit() and int(p[1]) > 0:
            holders.append({"pid": int(p[0]), "rss_kb": int(p[1]), "name": p[2]})
    d["top_rss"] = holders[:12]
    return d


def parse_run_txt(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    s = lines[0]
    e = lines[1]
    m = re.search(r"cap0 (\d+) tz0 (\d+) tzmax (\d+) mem_avail (\d+) swapfree (\d+) pswpout (\d+)", s)
    start = dict(zip(["cap0", "tz0", "tzmax", "mem_avail", "swapfree", "pswpout"],
                     map(int, m.groups()))) if m else {}
    m = re.search(r"rc (\d+) wall_s (\d+) killed (\d+) guarded (\d+) peak_rss_kb (\d+) cap0 (\d+) "
                  r"cap0min (\d+) cap0maxsample (\d+) tz0 (\d+) tzmax (\d+) tzmaxmaxsample (\d+) "
                  r"mem_avail (\d+) swapfree (\d+) pswpout (\d+) swap_delta_pages (\d+)", e)
    end = dict(zip(["rc", "wall_s", "killed", "guarded", "peak_rss_kb", "cap0", "cap0min",
                    "cap0maxsample", "tz0", "tzmax", "tzmaxmaxsample", "mem_avail", "swapfree",
                    "pswpout", "swap_delta_pages"], map(int, m.groups()))) if m else {}
    return start, end


def main():
    result = {
        "branch": "codex/c111-q6-acceptance",
        "base": "f47ac4510aafc54a8756f5b9ce721495ad8d1c45",
        "date": "2026-12-29",
        "project": "c111",
        "device": "NX741J",
        "serial": "324753221196",
        "endpoint": "adb -s 324753221196 (USB, ro.serialno=324753221196; 192.168.55.12:5555 was offline after reboot)",
        "band": {"low": 23.22, "high": 25.67, "ref": "c107 C1 24.4453 +-5%"},
        "SW_LIMIT_PAGES": 2097152,
        "status": "A1_BAND_FAIL_A_STOPPED_B_DONE",
        "A1": {"verdict": "NOT_ESTABLISHED", "windows": [], "interventions": [
            {"type": "time", "count": 1, "detail": "waited 5 min after the initial window (04:07:34 -> 04:12:39 JST), then warm0+warm1+clean"},
            {"type": "AC_power_maintained", "count": 1,
             "detail": "AC powered true confirmed before/after; no power source change; warm0+warm1+clean"},
        ]},
        "A2": {"status": "NOT_EXECUTED",
               "reason": "A1 clean window was not established (all 3 windows outside the frozen band); A lane stopped per instruction",
               "targets_attempted": []},
        "A3": {"status": "NOT_EXECUTED",
               "reason": "no A2 measurement; the reference sensitivity below is not a c111 measurement"},
    }

    for name, stem in WINDOWS:
        j = json.loads((LOGS / (stem + ".json")).read_text(encoding="utf-8"))
        pre = parse_pre_env((LOGS / ("c111-a1" + ("" if stem == "a1" else "-" + name) + "-pre-env.txt")).read_text(encoding="utf-8"))
        w = {"name": name, "label": WINDOW_LABEL[name], "started": j.get("started"),
             "status": j.get("status"), "clean_ms_per_token": j.get("clean_eval_ms_per_token"),
             "cycle_ms": j.get("clean_cycle_ms"), "D_g_ms": j.get("clean_D_g_ms"),
             "C16": j.get("clean_C16"), "band_ok": j.get("clean_band_ok"),
             "band_side": ("below" if j.get("clean_eval_ms_per_token", 0) < 23.22 else
                           ("above" if j.get("clean_eval_ms_per_token", 0) > 25.67 else "in")),
             "pre_env": pre}
        stages = []
        prefix = "c111-a1" if stem == "a1" else "c111-a1-" + name
        for suf in ["warm0", "warm1", "clean"]:
            tag = prefix + "-" + suf
            x = j["stages"][tag]
            st, en = parse_run_txt(LOGS / tag / "run" / "run.txt")
            stages.append({"tag": tag, "eval_ms_per_token": x.get("eval_ms_per_token"),
                           "eval_tps": x.get("eval_tps"), "D_g_ms": (x.get("spec_stats") or {}).get("D_g_ms_per_call"),
                           "sha": x.get("response_sha256"), "guarded": x.get("guarded"),
                           "killed": x.get("killed"), "rc": x.get("rc"),
                           "run_start": st, "run_end": en})
        w["stages"] = stages
        result["A1"]["windows"].append(w)

    # reboot effect: compare c110 initial window (before reboot) to c111 initial window
    result["A1"]["reboot_effect"] = {
        "c110_pre_env": {"uptime_s": 462027.18, "loadavg_1": 6.87, "mem_available_kb": 4917872},
        "c110_clean_start": {"uptime_s": 462052.08, "tz0_mc": 51500, "tzmax_mc": 52900,
                             "mem_available_kb": 5314784, "cap0_khz": 1785600,
                             "C1_ms_per_token": 32.43961, "D_g_ms": 17.19162,
                             "cycle_ms": 58.70025, "C16": 2.35332},
        "c111_pre_env": {"uptime_s": 1553.84, "loadavg_1": 4.73, "mem_available_kb": 8581632,
                         "tz0_mc": 32600, "tzmax_mc": 33200},
        "c111_clean_start": {"uptime_s": 1574.06, "tz0_mc": 51500, "tzmax_mc": 62000,
                             "mem_available_kb": 9906176, "cap0_khz": 3628800,
                             "C1_ms_per_token": 22.104805194805195,
                             "D_g_ms": 11.949428571428571,
                             "cycle_ms": 39.99917130488559, "C16": 1.5902717225809517},
        "note": "reboot reset uptime to 25.9 min and changed cap0 1.7856 -> 3.6288 GHz; C1 became faster than the frozen band (below 23.22). pre_env tz0 32600 rose to 51500 at clean start after two warmups.",
    }

    # A3 reference sensitivity (no c111 A2 measurement)
    c107_cycle = 44.2344
    T = 17.638333333333335
    c107_C16 = 1.7367
    c107_D = 13.6014
    acc_levels = {"measured_chain_jp_capital": 1.8095238095238095,
                  "B1_oracle_weighted_5prompts": 2.435185185185185,
                  "galaxy_sampling": 5.37, "galaxy_greedy": 6.46}
    rows = []
    for k, mean in acc_levels.items():
        budget = 5.0 * mean
        tps = mean / c107_cycle * 1000.0
        rows.append({"name": k, "mean": mean, "cycle_budget_ms": budget, "tps_at_c107_cycle": tps,
                     "excess_ms": c107_cycle - budget})
    result["A3"]["reference_sensitivity"] = {
        "basis": "c107 frozen reference cycle 44.2344 ms (not a c111 measurement)",
        "T_c103": T, "c107_C16": c107_C16, "c107_D_ms": c107_D, "c107_verify_wall_ms": c107_cycle - c107_D,
        "rows": rows,
        "d_lane_gap": {
            "oracle_budget_ms": 5.0 * 2.435185185185185,
            "verify_wall_c107_ms": c107_cycle - c107_D,
            "d_with_c107_verify": 5.0 * 2.435185185185185 - (c107_cycle - c107_D),
            "verify_at_69gbs_est_ms": 20.97704149068323,
            "note": "even with D=0 and the c110 69GB/s op-sum estimate (20.977 ms), cycle > 12.18 ms budget for oracle mean; D alone (13.60 ms) exceeds the whole budget",
        },
    }

    # B section
    b1 = json.loads((LOGS / "b1-analysis.json").read_text(encoding="utf-8"))
    ps = b1["prompts"]
    tot = sum(ps[p]["cycles"] for p in ps)
    agg = {"cycles": tot, "generated_tokens": sum(ps[p].get("generated_tokens", 0) for p in ps)}
    for key in ["chain_acc_sum", "oracle_acc_sum"]:
        agg[key] = sum(ps[p].get(key, 0) for p in ps)
    agg["chain_mean"] = 1.0 + agg["chain_acc_sum"] / tot
    agg["oracle_mean"] = 1.0 + agg["oracle_acc_sum"] / tot
    agg["trees"] = {}
    for m in ["16", "32", "34", "35", "64"]:
        s = sum(ps[p]["trees"][m]["acc_sum"] for p in ps)
        agg["trees"][m] = {"acc_sum": s, "mean": 1.0 + s / tot}
    agg["per_prompt"] = {p: {"cycles": ps[p]["cycles"], "chain_mean": ps[p]["chain_mean"],
                             "oracle_mean": ps[p]["oracle_mean"],
                             "tree16_mean": ps[p]["trees"]["16"]["mean"],
                             "tree34_mean": ps[p]["trees"]["34"]["mean"],
                             "tree64_mean": ps[p]["trees"]["64"]["mean"]} for p in ps}
    agg["survival"] = {
        "chain": [sum(ps[p]["chain_survival"][i] for p in ps) for i in range(15)],
        "oracle": [sum(ps[p]["oracle_survival"][i] for p in ps) for i in range(15)],
        "tree16": [sum(ps[p]["trees"]["16"]["survival"][i] for p in ps) for i in range(15)],
        "tree34": [sum(ps[p]["trees"]["34"]["survival"][i] for p in ps) for i in range(15)],
        "tree64": [sum(ps[p]["trees"]["64"]["survival"][i] for p in ps) for i in range(15)],
    }
    agg["censored_depth_counts"] = {
        str(d): sum(ps[p]["censored_depth_counts"][str(d)] for p in ps) for d in range(1, 16)}
    # censored-excluded mean for jp_capital (denominator = cycles with T_i length >= d)
    jp = ps["jp_capital"]
    ce = {}
    for key, surv in [("chain", jp["chain_survival"]), ("tree34", jp["trees"]["34"]["survival"]),
                      ("oracle", jp["oracle_survival"])]:
        s = sum(c / (jp["cycles"] - int(jp["censored_depth_counts"][str(d)]))
                for d, c in enumerate(surv, 1))
        ce[key] = 1.0 + s
    agg["jp_capital_censored_excluded_mean"] = ce
    result["B2"] = {
        "go_condition": "correctness + measured cycle <= 5 ms * measured mean",
        "verdict": "NO-GO with current measurements",
        "oracle_cycle_budget_ms": 5.0 * 2.435185185185185,
        "c107_cycle_ms": c107_cycle,
        "oracle_excess_ms": c107_cycle - 5.0 * 2.435185185185185,
        "tree34_cycle_budget_ms": 5.0 * 2.2962962962962963,
        "tree34_excess_ms": c107_cycle - 5.0 * 2.2962962962962963,
        "galaxy_greedy_budget_ms": 5.0 * 6.46,
        "galaxy_greedy_excess_ms": c107_cycle - 5.0 * 6.46,
        "verify_wall_c107_ms": c107_cycle - c107_D,
        "note": "c107 reference cycle is not a c111 measurement; c111 A2 was not executed",
    }
    result["B"] = {"B0": {"status": "DONE", "prompts": ps and
                          json.loads((LOGS / "b0.json").read_text(encoding="utf-8")).get("prompts_summary", {}),
                          "record": "logs/c111-b0-<prompt>/record.jsonl",
                          "diagnostic_build": "c111 build, GGML_C111_RECORD_PATH env set; q6 cap env unset (baseline)"},
                   "B1": agg}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
