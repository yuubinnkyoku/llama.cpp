#!/usr/bin/env python3
"""W5.1 same-session paired off vs k5 speed validation."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

RES = Path(r"D:\llada-w0\device\w5.1-paired-results-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
W41 = EV.parents[1] / "phase04-speed" / "evidence" / "w41-validation-20261222.json"
W5 = EV / "w5-20261222-stageb-validation.json"
OUT = EV / "w5.1-20261222-paired-validation.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
REF41 = {r["prompt"]: r for r in json.loads(W41.read_text())["rows"]}
REF5 = {r["prompt"]: r for r in json.loads(W5.read_text())["5"]["rows"]}


def metrics(p):
    return dict(x.split("=", 1) for x in p.read_text().splitlines() if "=" in x)


def total_ms(p):
    return float(re.search(r"total time: ([\d.]+)ms", p.read_text(errors="replace")).group(1))


def token_hash(d):
    ids = d["output_tokens"][d["n_input"] :]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def median(vals):
    return statistics.median(vals)


def summarize(vals):
    return {
        "median": median(vals),
        "mean": statistics.mean(vals),
        "min": min(vals),
        "max": max(vals),
    }


def main():
    runs = {}
    sequence = []
    for rep in [1, 2]:
        arms = ["off", "k5"] if rep == 1 else ["k5", "off"]
        for id in IDS:
            for arm in arms:
                tag = f"w51_20261222_r{rep}_{arm}_{id}"
                d = json.loads((RES / f"{tag}.json").read_text())
                m = metrics(RES / f"{tag}.metrics.txt")
                x = {
                    "order": len(sequence) + 1,
                    "round": rep,
                    "arm": arm,
                    "prompt": id,
                    "tag": tag,
                    "hash": token_hash(d),
                    "n_forward": d["n_forward"],
                    "n_output_tokens": d["n_output_tokens"],
                    "first_eos_position": d["first_eos_position"],
                    "early_stopped": d["early_stopped"],
                    "internal_ms": total_ms(RES / f"{tag}.log"),
                    "wall_ms": int(m["wall_ms"]),
                    "per_forward_ms": total_ms(RES / f"{tag}.log") / d["n_forward"],
                    "rc": int(m["rc"]),
                    "peak_swap_kb": int(m["peak_swap_kb"]),
                }
                if arm == "off":
                    x["anchor_match"] = x["hash"] == REF41[id]["on_hash"]
                    x["anchor_n_forward"] = REF41[id]["on_n_forward"]
                else:
                    x["anchor_match"] = x["hash"] == REF5[id]["hash"]
                    x["anchor_n_forward"] = REF5[id]["n_forward"]
                runs[(rep, arm, id)] = x
                sequence.append(x)

    pairs = []
    for rep in [1, 2]:
        for id in IDS:
            o = runs[(rep, "off", id)]
            k = runs[(rep, "k5", id)]
            pairs.append({
                "round": rep,
                "prompt": id,
                "off_wall_ms": o["wall_ms"], "k5_wall_ms": k["wall_ms"],
                "wall_gain_ms": o["wall_ms"] - k["wall_ms"],
                "wall_gain_pct": (o["wall_ms"] - k["wall_ms"]) / o["wall_ms"] * 100,
                "off_internal_ms": o["internal_ms"], "k5_internal_ms": k["internal_ms"],
                "internal_gain_ms": o["internal_ms"] - k["internal_ms"],
                "internal_gain_pct": (o["internal_ms"] - k["internal_ms"]) / o["internal_ms"] * 100,
                "off_forward": o["n_forward"], "k5_forward": k["n_forward"],
                "forward_saved": o["n_forward"] - k["n_forward"],
                "off_per_forward_ms": o["per_forward_ms"],
                "k5_per_forward_ms": k["per_forward_ms"],
                "per_forward_diff_pct": (k["per_forward_ms"] / o["per_forward_ms"] - 1) * 100,
            })

    wall_gain_pct = [p["wall_gain_pct"] for p in pairs]
    internal_gain_pct = [p["internal_gain_pct"] for p in pairs]
    pf_diff = [p["per_forward_diff_pct"] for p in pairs]
    positive = sum(x > 0 for x in wall_gain_pct)
    all_wall_off = [runs[(rep, "off", i)]["wall_ms"] for rep in [1, 2] for i in IDS]
    all_wall_k5 = [runs[(rep, "k5", i)]["wall_ms"] for rep in [1, 2] for i in IDS]
    all_int_off = [runs[(rep, "off", i)]["internal_ms"] for rep in [1, 2] for i in IDS]
    all_int_k5 = [runs[(rep, "k5", i)]["internal_ms"] for rep in [1, 2] for i in IDS]

    repro = {}
    for arm in ["off", "k5"]:
        wr = [(runs[(2, arm, i)]["wall_ms"] - runs[(1, arm, i)]["wall_ms"]) / runs[(1, arm, i)]["wall_ms"] * 100 for i in IDS]
        ir = [(runs[(2, arm, i)]["internal_ms"] - runs[(1, arm, i)]["internal_ms"]) / runs[(1, arm, i)]["internal_ms"] * 100 for i in IDS]
        repro[arm] = {"wall_r2_minus_r1_pct": summarize(wr), "internal_r2_minus_r1_pct": summarize(ir),
                      "wall_abs_pct_median": median([abs(x) for x in wr])}
    same_sign = sum((runs[(1, "off", i)]["wall_ms"] - runs[(1, "k5", i)]["wall_ms"]) *
                    (runs[(2, "off", i)]["wall_ms"] - runs[(2, "k5", i)]["wall_ms"]) > 0 for i in IDS)

    # Sensitivities only: not the pre-frozen criterion.
    def sens_without(rep, prompt):
        pr = [p for p in pairs if not (p["round"] == rep and p["prompt"] == prompt)]
        return {
            "n": len(pr),
            "wall_gain_pct_median": median([p["wall_gain_pct"] for p in pr]),
            "wall_gain_pct_mean": statistics.mean([p["wall_gain_pct"] for p in pr]),
            "per_forward_diff_pct_median": median([p["per_forward_diff_pct"] for p in pr]),
            "per_forward_diff_pct_mean": statistics.mean([p["per_forward_diff_pct"] for p in pr]),
        }

    anchors = {
        "off_hash_matches_w41_on": sum(r["anchor_match"] for r in sequence if r["arm"] == "off"),
        "k5_hash_matches_w5": sum(r["anchor_match"] for r in sequence if r["arm"] == "k5"),
        "round_hash_equal_all_prompts": all(runs[(1, a, i)]["hash"] == runs[(2, a, i)]["hash"]
                                            for a in ["off", "k5"] for i in IDS),
        "off_n_forward_matches_w41": sum(r["n_forward"] == r["anchor_n_forward"] for r in sequence if r["arm"] == "off"),
        "k5_n_forward_matches_w5": sum(r["n_forward"] == r["anchor_n_forward"] for r in sequence if r["arm"] == "k5"),
    }

    out = {
        "transport": {"configured_serial": "100.108.106.81:5555", "board_serial": "324753221196",
                      "device_model": "NX741J", "fixed_wifi_serial_unreachable": "192.168.55.12:5555"},
        "condition": "IQ4_XS; s32 steps160; c192 ub160 ngl33; algorithm4 greedy temp0 seed1234; Stage A on; both arms in one gate session; round1 off->k5 per prompt, round2 k5->off.",
        "runs": sequence,
        "pairs": pairs,
        "checks": {
            "n_runs": len(sequence), "all_rc0": all(r["rc"] == 0 for r in sequence),
            "max_peak_swap_kb": max(r["peak_swap_kb"] for r in sequence),
            "anchors": anchors,
        },
        "aggregate": {
            "wall_gain_pct_pairs": summarize(wall_gain_pct),
            "wall_gain_ms_pairs": summarize([p["wall_gain_ms"] for p in pairs]),
            "internal_gain_pct_pairs": summarize(internal_gain_pct),
            "per_forward_diff_pct_pairs": summarize(pf_diff),
            "positive_wall_pairs": positive,
            "forward_off_total": sum(r["n_forward"] for r in sequence if r["arm"] == "off"),
            "forward_k5_total": sum(r["n_forward"] for r in sequence if r["arm"] == "k5"),
            "forward_reduction_pct": (1 - sum(r["n_forward"] for r in sequence if r["arm"] == "k5") /
                                      sum(r["n_forward"] for r in sequence if r["arm"] == "off")) * 100,
            "off_wall_median_ms": median(all_wall_off), "k5_wall_median_ms": median(all_wall_k5),
            "off_internal_median_ms": median(all_int_off), "k5_internal_median_ms": median(all_int_k5),
            "off_per_forward_median_ms": median(r["per_forward_ms"] for r in sequence if r["arm"] == "off"),
            "k5_per_forward_median_ms": median(r["per_forward_ms"] for r in sequence if r["arm"] == "k5"),
            "off_per_forward_aggregate_ms": sum(all_int_off) / sum(r["n_forward"] for r in sequence if r["arm"] == "off"),
            "k5_per_forward_aggregate_ms": sum(all_int_k5) / sum(r["n_forward"] for r in sequence if r["arm"] == "k5"),
        },
        "criterion": {
            "pre_frozen": "median paired wall improvement >= +3%",
            "median_paired_wall_improvement_pct": median(wall_gain_pct),
            "pass": median(wall_gain_pct) >= 3.0,
            "same_session_k5_wall_median_ms": median(all_wall_k5),
            "25s_target_pass": median(all_wall_k5) < 25000,
        },
        "reproducibility": {"arm_round2_minus_round1": repro, "same_sign_pair_prompt_count": same_sign,
                            "same_sign_pair_prompt_total": 8},
        "sensitivity_not_criterion": {
            "without_round1_math_pair": sens_without(1, "math"),
            "without_round1_math2_pair": sens_without(1, "math2"),
        },
        "notes": "W5.1 requested no quality rerun; quality gate PASS (k5) from W5 is reused. No Stage B adoption if criterion fails -> no Task B preset/Box update."
    }
    out["by_round"] = {}
    for rep in [1, 2]:
        rp = [p for p in pairs if p["round"] == rep]
        rr = [r for r in sequence if r["round"] == rep]
        out["by_round"][str(rep)] = {
            "wall_gain_pct_median": median([p["wall_gain_pct"] for p in rp]),
            "wall_gain_pct_mean": statistics.mean([p["wall_gain_pct"] for p in rp]),
            "internal_gain_pct_median": median([p["internal_gain_pct"] for p in rp]),
            "per_forward_diff_pct_median": median([p["per_forward_diff_pct"] for p in rp]),
            "per_forward_diff_pct_mean": statistics.mean([p["per_forward_diff_pct"] for p in rp]),
            "off_wall_median_ms": median([r["wall_ms"] for r in rr if r["arm"] == "off"]),
            "k5_wall_median_ms": median([r["wall_ms"] for r in rr if r["arm"] == "k5"]),
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)
    print(json.dumps(out["checks"], indent=2))
    print(json.dumps(out["aggregate"], indent=2))
    print(json.dumps(out["criterion"], indent=2))
    print(json.dumps(out["reproducibility"], indent=2))
    print(json.dumps(out["sensitivity_not_criterion"], indent=2))


if __name__ == "__main__":
    main()
