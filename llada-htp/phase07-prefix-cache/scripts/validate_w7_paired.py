#!/usr/bin/env python3
"""W7 same-session 32-run, counterbalanced off/on(R=32) paired speed validation."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

RES = Path(r"D:\llada-w0\device\w7-paired-results-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
W41 = EV.parents[1] / "phase04-speed" / "evidence" / "w41-validation-20261222.json"
QUAL = EV / "w7-20261223-quality-r32-validation.json"
OUT = EV / "w7-20261223-paired-r32-validation.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
R = 32
REF = {r["prompt"]: r for r in json.loads(W41.read_text())["rows"]}
QUAL_ROWS = {r["prompt"]: r for r in json.loads(QUAL.read_text())["rows"]}


def token_hash(d):
    return hashlib.sha256(
        json.dumps(d["output_tokens"][d["n_input"] :], separators=(",", ":")).encode()
    ).hexdigest()


def metricsfile(p):
    return dict(x.split("=", 1) for x in p.read_text().splitlines() if "=" in x)


def parse_total(text):
    m = re.search(r"total time: ([0-9.]+)ms", text)
    return float(m.group(1)) if m else None


def parse_sampling(text):
    m = re.search(r"sampling time per step: ([0-9.]+)ms", text)
    return float(m.group(1)) * 160.0 if m else None


def parse_stats(text):
    m = re.search(
        r"diffusion prefix-cache stats: R=(\d+) refresh_calls=(\d+) refresh_rows=(\d+) "
        r"refresh_time_ms=([0-9.]+) active_calls=(\d+) active_rows=(\d+) "
        r"active_time_ms=([0-9.]+) graph_reused=(\d+) graph_reallocs_same=(\d+) "
        r"graph_reallocs_diff=(\d+)",
        text,
    )
    if not m:
        return None
    ints = [0, 1, 2, 4, 5, 7, 8, 9]
    fl = [3, 6]
    names = ["R", "refresh_calls", "refresh_rows", "refresh_time_ms", "active_calls",
             "active_rows", "active_time_ms", "graph_reused", "graph_reallocs_same",
             "graph_reallocs_diff"]
    vals = list(m.groups())
    for i in ints:
        vals[i] = int(vals[i])
    for i in fl:
        vals[i] = float(vals[i])
    return dict(zip(names, vals))


def median(xs):
    return statistics.median(xs)


def summarize(xs):
    return {"median": median(xs), "mean": statistics.mean(xs), "min": min(xs), "max": max(xs)}


def main():
    order = []
    runs = {}
    for rep in (1, 2):
        arms = ("off", "on") if rep == 1 else ("on", "off")
        for id in IDS:
            for arm in arms:
                tag = f"w7_20261222_s_r32_rr{rep}_{arm}_{id}"
                jp = RES / f"{tag}.json"
                lp = RES / f"{tag}.log"
                mp = RES / f"{tag}.metrics.txt"
                d = json.loads(jp.read_text())
                m = metricsfile(mp)
                log = lp.read_text(errors="replace")
                st = parse_stats(log)
                internal = parse_total(log)
                sampling = parse_sampling(log)
                x = {
                    "order": len(order) + 1, "round": rep, "arm": arm, "prompt": id,
                    "tag": tag, "hash": token_hash(d), "n_forward": d["n_forward"],
                    "n_output_tokens": d["n_output_tokens"],
                    "first_eos_position": d["first_eos_position"],
                    "early_stopped": d["early_stopped"],
                    "internal_ms": internal, "sampling_total_ms": sampling,
                    "wall_ms": int(m["wall_ms"]), "rc": int(m["rc"]),
                    "peak_swap_kb": int(m["peak_swap_kb"]),
                    "stats": st,
                }
                if arm == "off":
                    x["anchor_hash_ok"] = x["hash"] == REF[id]["on_hash"]
                    x["anchor_n_forward_ok"] = x["n_forward"] == REF[id]["on_n_forward"]
                    x["forward_type_count"] = {"full_canvas": x["n_forward"]}
                    x["forward_type_time_ms"] = {"full_canvas": internal - sampling}
                    x["full_canvas_per_forward_ms"] = (internal - sampling) / x["n_forward"]
                else:
                    x["anchor_hash_ok"] = x["hash"] == QUAL_ROWS[id]["runs"]["on_r1"]["hash"]
                    x["anchor_n_forward_ok"] = x["n_forward"] == QUAL_ROWS[id]["runs"]["on_r1"]["n_forward"]
                    x["forward_type_count"] = {
                        "refresh": st["refresh_calls"], "active": st["active_calls"]
                    }
                    x["forward_type_time_ms"] = {
                        "refresh": st["refresh_time_ms"], "active": st["active_time_ms"]
                    }
                    x["refresh_per_forward_ms"] = st["refresh_time_ms"] / st["refresh_calls"]
                    x["active_per_forward_ms"] = st["active_time_ms"] / st["active_calls"]
                    x["on_forward_total_ms"] = st["refresh_time_ms"] + st["active_time_ms"]
                    x["on_unattributed_ms"] = internal - x["on_forward_total_ms"]
                    x["calls_add_up_to_n_forward"] = (
                        st["refresh_calls"] + st["active_calls"] == d["n_forward"]
                    )
                    x["rows_add_up"] = (
                        st["refresh_rows"] + st["active_rows"]
                        == st["refresh_calls"] * 160 + st["active_calls"] * 32
                    )
                    x["graph_reallocs_diff_zero"] = st["graph_reallocs_diff"] == 0
                    x["refresh_is_block_start_only"] = st["refresh_calls"] == (d["n_forward"] + 31) // 32
                runs[(rep, arm, id)] = x
                order.append(x)

    pairs = []
    for rep in (1, 2):
        for id in IDS:
            o = runs[(rep, "off", id)]
            n = runs[(rep, "on", id)]
            pair = {
                "round": rep, "prompt": id,
                "off_wall_ms": o["wall_ms"], "on_wall_ms": n["wall_ms"],
                "wall_gain_ms": o["wall_ms"] - n["wall_ms"],
                "wall_gain_pct": (o["wall_ms"] - n["wall_ms"]) / o["wall_ms"] * 100.0,
                "off_internal_ms": o["internal_ms"], "on_internal_ms": n["internal_ms"],
                "internal_gain_ms": o["internal_ms"] - n["internal_ms"],
                "internal_gain_pct": (o["internal_ms"] - n["internal_ms"]) / o["internal_ms"] * 100.0,
                "off_n_forward": o["n_forward"], "on_n_forward": n["n_forward"],
                "off_full_canvas_calls": o["n_forward"],
                "on_refresh_calls": n["stats"]["refresh_calls"],
                "on_active_calls": n["stats"]["active_calls"],
                "off_full_canvas_rows": o["n_forward"] * 160,
                "on_refresh_rows": n["stats"]["refresh_rows"],
                "on_active_rows": n["stats"]["active_rows"],
                "off_full_canvas_per_forward_ms": o["full_canvas_per_forward_ms"],
                "on_refresh_per_forward_ms": n["refresh_per_forward_ms"],
                "on_active_per_forward_ms": n["active_per_forward_ms"],
                "on_forward_total_ms": n["on_forward_total_ms"],
                "on_forward_expected_ms": (
                    n["stats"]["refresh_calls"] * n["refresh_per_forward_ms"]
                    + n["stats"]["active_calls"] * n["active_per_forward_ms"]
                ),
                "on_sampling_total_ms": n["sampling_total_ms"],
                "off_sampling_total_ms": o["sampling_total_ms"],
                "on_unattributed_ms": n["on_unattributed_ms"],
            }
            pair["predicted_vs_observed_delta_ms"] = (
                pair["on_forward_expected_ms"] - pair["on_forward_total_ms"]
            )
            pair["budget_gain_ms"] = (
                o["full_canvas_per_forward_ms"] * o["n_forward"] - pair["on_forward_total_ms"]
            )
            pairs.append(pair)

    wall_gain = [p["wall_gain_pct"] for p in pairs]
    int_gain = [p["internal_gain_pct"] for p in pairs]
    all_off_w = [r["wall_ms"] for r in order if r["arm"] == "off"]
    all_on_w = [r["wall_ms"] for r in order if r["arm"] == "on"]
    all_off_i = [r["internal_ms"] for r in order if r["arm"] == "off"]
    all_on_i = [r["internal_ms"] for r in order if r["arm"] == "on"]
    all_on_ref = [r["refresh_per_forward_ms"] for r in order if r["arm"] == "on"]
    all_on_act = [r["active_per_forward_ms"] for r in order if r["arm"] == "on"]
    on_runs = [r for r in order if r["arm"] == "on"]
    off_runs = [r for r in order if r["arm"] == "off"]

    checks = {
        "n_runs": len(order),
        "all_rc0": all(r["rc"] == 0 for r in order),
        "decode_error_count": sum(
            (RES / f"w7_20261222_s_r32_rr{rep}_{arm}_{id}.log").read_text(errors="replace").count("failed to decode")
            for rep in (1, 2) for arm in ("off", "on") for id in IDS
        ),
        "max_peak_swap_kb": max(r["peak_swap_kb"] for r in order),
        "off_hash_matches_w41_on_16_of_16": sum(r["anchor_hash_ok"] for r in off_runs),
        "off_n_forward_matches_w41_16_of_16": sum(r["anchor_n_forward_ok"] for r in off_runs),
        "on_hash_matches_quality_candidate_16_of_16": sum(r["anchor_hash_ok"] for r in on_runs),
        "on_n_forward_matches_quality_candidate_16_of_16": sum(r["anchor_n_forward_ok"] for r in on_runs),
        "round_hash_equal_all_prompts_both_arms": all(
            runs[(1, a, i)]["hash"] == runs[(2, a, i)]["hash"] for a in ("off", "on") for i in IDS
        ),
        "on_type_counts_add_to_n_forward_16_of_16": sum(r["calls_add_up_to_n_forward"] for r in on_runs),
        "on_rows_add_up_16_of_16": sum(r["rows_add_up"] for r in on_runs),
        "on_graph_reallocs_diff_zero_16_of_16": sum(r["graph_reallocs_diff_zero"] for r in on_runs),
        "on_refresh_block_start_count_16_of_16": sum(r["refresh_is_block_start_only"] for r in on_runs),
    }

    out = {
        "scope": "W7 same gate session; 8 prompts x {off,on(R=32)} x 2 rounds; per-prompt pair together; round2 order reversed.",
        "conditions": "IQ4_XS SHAs in gate log; block32; steps160; c192; ub160; ngl33; algorithm4; greedy; temp0; seed1234; --diffusion-early-stop; on adds --diffusion-prefix-cache --diffusion-cache-refresh 32.",
        "gate_log": r"D:\llada-w0\logs\w7_20261223_0239_paired-r32.log",
        "runs": order,
        "pairs": pairs,
        "checks": checks,
        "aggregate": {
            "wall_gain_pct_pairs": summarize(wall_gain),
            "internal_gain_pct_pairs": summarize(int_gain),
            "wall_gain_ms_pairs": summarize([p["wall_gain_ms"] for p in pairs]),
            "positive_wall_pairs": sum(v > 0 for v in wall_gain),
            "off_wall_median_ms": median(all_off_w),
            "on_wall_median_ms": median(all_on_w),
            "off_internal_median_ms": median(all_off_i),
            "on_internal_median_ms": median(all_on_i),
            "off_refresh_or_full_calls_total": sum(r["n_forward"] for r in off_runs),
            "on_refresh_calls_total": sum(r["stats"]["refresh_calls"] for r in on_runs),
            "on_active_calls_total": sum(r["stats"]["active_calls"] for r in on_runs),
            "off_full_canvas_rows_total": sum(r["n_forward"] * 160 for r in off_runs),
            "on_refresh_rows_total": sum(r["stats"]["refresh_rows"] for r in on_runs),
            "on_active_rows_total": sum(r["stats"]["active_rows"] for r in on_runs),
            "on_refresh_per_forward_ms": summarize(all_on_ref),
            "on_active_per_forward_ms": summarize(all_on_act),
            "off_full_canvas_per_forward_ms": summarize(
                [r["full_canvas_per_forward_ms"] for r in off_runs]
            ),
            "on_forward_total_ms_sum": sum(r["on_forward_total_ms"] for r in on_runs),
            "on_internal_ms_sum": sum(r["internal_ms"] for r in on_runs),
            "on_unattributed_ms_sum": sum(r["on_unattributed_ms"] for r in on_runs),
            "off_forward_total_ms_sum": sum(r["forward_type_time_ms"]["full_canvas"] for r in off_runs),
            "on_expected_from_types_ms_max_abs_error": max(
                abs(p["predicted_vs_observed_delta_ms"]) for p in pairs
            ),
        },
        "criterion": {
            "pre_frozen": "median paired wall improvement >= +30%",
            "median_paired_wall_improvement_pct": median(wall_gain),
            "speed_pass": median(wall_gain) >= 30.0,
            "same_session_on_wall_median_ms": median(all_on_w),
            "same_session_off_wall_median_ms": median(all_off_w),
            "25s_target_pass": median(all_on_w) < 25000.0,
        },
        "by_round": {},
        "conclusion": None,
    }
    for rep in (1, 2):
        rp = [p for p in pairs if p["round"] == rep]
        out["by_round"][str(rep)] = {
            "wall_gain_pct_median": median([p["wall_gain_pct"] for p in rp]),
            "wall_gain_pct_mean": statistics.mean([p["wall_gain_pct"] for p in rp]),
            "internal_gain_pct_median": median([p["internal_gain_pct"] for p in rp]),
            "off_wall_median_ms": median([p["off_wall_ms"] for p in rp]),
            "on_wall_median_ms": median([p["on_wall_ms"] for p in rp]),
        }
    out["conclusion"] = (
        "Adoption criterion not met: median paired wall improvement below +30%."
        if not out["criterion"]["speed_pass"] else "Speed criterion passed (quality still needs final Vibe read)."
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT)
    print(json.dumps(checks, indent=2))
    print(json.dumps(out["aggregate"], indent=2))
    print(json.dumps(out["criterion"], indent=2))
    print(json.dumps(out["by_round"], indent=2))
    print("CONCLUSION:", out["conclusion"])


if __name__ == "__main__":
    main()
