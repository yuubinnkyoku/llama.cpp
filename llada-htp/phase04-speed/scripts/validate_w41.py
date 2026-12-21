#!/usr/bin/env python3
"""Validate W4.1 IQ4_XS early-stop on/off pairs and report pair and aggregate times."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

RES = Path(r"D:\llada-w0\device\w4.1-results-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
OUT = EV / "w41-validation-20261222.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
SWAP_GUARD_KB = 1536 * 1024


def load(path):
    return json.loads(path.read_text())


def metrics(path):
    return dict(x.split("=", 1) for x in path.read_text().splitlines() if "=" in x)


def gen(d):
    return d["output_tokens"][d["n_input"] :]


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def total_ms(path):
    hit = re.search(r"total time: ([\d.]+)ms", path.read_text(errors="replace"))
    return float(hit.group(1)) if hit else None


def stats(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def main():
    rows = []
    for id in IDS:
        tag_off = f"w41_20261222_off_{id}"
        tag_on = f"w41_20261222_on_{id}"
        off = load(RES / f"{tag_off}.json")
        on = load(RES / f"{tag_on}.json")
        w4 = load(EV / "results" / f"w4_c2_IQ4_XS_r1_{id}.json")
        oi, ni, wi = gen(off), gen(on), gen(w4)
        eos = next((i for i, x in enumerate(oi) if x == 2), -1)
        target = oi[: eos + 1] if eos >= 0 else oi
        moff = metrics(RES / f"{tag_off}.metrics.txt")
        mon = metrics(RES / f"{tag_on}.metrics.txt")
        off_total = total_ms(RES / f"{tag_off}.log")
        on_total = total_ms(RES / f"{tag_on}.log")
        nf_off = off.get("n_forward")
        nf_on = on.get("n_forward")
        expected_on = ((eos // 32) + 1) * 32 if eos >= 0 else len(off["step_tokens"])
        row = {
            "prompt": id,
            "off_hash": token_hash(oi),
            "on_hash": token_hash(ni),
            "w4_c2_hash": token_hash(wi),
            "off_len": len(oi),
            "on_len": len(ni),
            "first_eos_off": eos,
            "first_eos_on": on.get("first_eos_position"),
            "off_equals_w4_c2": oi == wi,
            "on_equals_off_prefix": ni == target,
            "on_ends_with_eos": bool(eos >= 0 and ni and ni[-1] == 2),
            "on_has_no_token_after_eos": len(ni) == len(target),
            "off_n_output_tokens": off.get("n_output_tokens"),
            "on_n_output_tokens": on.get("n_output_tokens"),
            "on_early_stopped": on.get("early_stopped"),
            "on_first_eos_block": on.get("first_eos_block"),
            "off_n_forward": nf_off,
            "on_n_forward": nf_on,
            "expected_on_forward": expected_on,
            "n_forward_ok": nf_on == expected_on and nf_off == 129,
            "off_rc": int(moff["rc"]),
            "on_rc": int(mon["rc"]),
            "off_peak_swap_kb": int(moff["peak_swap_kb"]),
            "on_peak_swap_kb": int(mon["peak_swap_kb"]),
            "swap_ok": int(moff["peak_swap_kb"]) <= SWAP_GUARD_KB and int(mon["peak_swap_kb"]) <= SWAP_GUARD_KB,
            "off_total_ms": off_total,
            "on_total_ms": on_total,
            "off_wall_ms": int(moff["wall_ms"]),
            "on_wall_ms": int(mon["wall_ms"]),
            "on_save_total_ms": off_total - on_total,
            "on_save_wall_ms": int(moff["wall_ms"]) - int(mon["wall_ms"]),
            "on_save_total_pct": 100.0 * (off_total - on_total) / off_total,
            "on_save_wall_pct": 100.0 * (int(moff["wall_ms"]) - int(mon["wall_ms"])) / int(moff["wall_ms"]),
        }
        rows.append(row)

    off_totals = [r["off_total_ms"] for r in rows]
    on_totals = [r["on_total_ms"] for r in rows]
    off_walls = [r["off_wall_ms"] for r in rows]
    on_walls = [r["on_wall_ms"] for r in rows]
    agg = {
        "off_total_ms": stats(off_totals),
        "on_total_ms": stats(on_totals),
        "off_wall_ms": stats(off_walls),
        "on_wall_ms": stats(on_walls),
        "off_n_output_total": sum(r["off_len"] for r in rows),
        "on_n_output_total": sum(r["on_len"] for r in rows),
        "off_save_total_ms": stats([r["on_save_total_ms"] for r in rows]),
        "on_save_total_pct": stats([r["on_save_total_pct"] for r in rows]),
        "off_tok_s_wall_median": statistics.median(128 / (r["off_wall_ms"] / 1000) for r in rows),
        "on_tok_s_wall_median": statistics.median(r["on_len"] / (r["on_wall_ms"] / 1000) for r in rows),
    }
    out = {
        "conditions": "IQ4_XS, s32, 128 tokens, c192 ub160 ngl33, algorithm4 greedy, seed1234; one gate session; 8 prompts x off/on",
        "rows": rows,
        "aggregate": agg,
        "checks": {
            "all_off_equal_w4_c2": all(r["off_equals_w4_c2"] for r in rows),
            "all_on_equals_off_prefix": all(r["on_equals_off_prefix"] for r in rows),
            "all_on_no_tokens_after_eos": all(r["on_has_no_token_after_eos"] for r in rows),
            "all_on_ends_with_eos_if_eos": all(
                (r["on_ends_with_eos"] if r["first_eos_off"] >= 0 else True) for r in rows
            ),
            "all_forward_ok": all(r["n_forward_ok"] for r in rows),
            "all_rc0": all(r["off_rc"] == 0 and r["on_rc"] == 0 for r in rows),
            "all_swap_ok": all(r["swap_ok"] for r in rows),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["checks"], indent=2))
    print(json.dumps(agg, indent=2))
    for r in rows:
        print(r["prompt"], "eos", r["first_eos_off"], "fwd", r["off_n_forward"], "->", r["on_n_forward"],
              "len", r["off_len"], "->", r["on_len"], "total", round(r["off_total_ms"], 1), "->", round(r["on_total_ms"], 1),
              "wall", r["off_wall_ms"], "->", r["on_wall_ms"], "prefix", r["on_equals_off_prefix"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
