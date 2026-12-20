#!/usr/bin/env python3
"""Validate W3 Stage A against W2 full-generation prefixes."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

W2 = Path(__file__).resolve().parents[2] / "phase02-quality" / "evidence" / "results"
W3 = Path(r"D:\llada-w0\device\w3-results")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w3-validation.json"

IDS128 = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
IDS64 = ["math", "chat", "knowledge1"]
SWAP_GUARD_KB = 1024 * 1024


def load(path):
    return json.loads(path.read_text())


def metrics(path):
    return dict(x.split("=", 1) for x in path.read_text().splitlines() if "=" in x)


def gen(d):
    return d["output_tokens"][d["n_input"] :]


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def first_eos(ids):
    return ids.index(2) if 2 in ids else -1


def total_ms(path):
    hit = re.search(r"total time: ([\d.]+)ms", path.read_text(errors="replace"))
    return float(hit.group(1)) if hit else None


def compare_one(tokens, prefix):
    return tokens == prefix, next((i for i, (a, b) in enumerate(zip(tokens, prefix)) if a != b), None)


def main():
    out = {"sets": {}}
    for set_name, ids, step_count, prm in (("128", IDS128, 160, "long_q6_s32"), ("64", IDS64, 96, "q6_s32")):
        rows = []
        for id in ids:
            off_tag = f"w3_{set_name}_off_{id}"
            on_tag = f"w3_{set_name}_on_{id}"
            w2_tag = f"{prm}_{id}"
            wo = load(W2 / f"{w2_tag}.json")
            w3o = load(W3 / f"{off_tag}.json")
            w3n = load(W3 / f"{on_tag}.json")
            oi, ni, wi = gen(w3o), gen(w3n), gen(wo)
            eos_off = first_eos(oi)
            eos_w2 = first_eos(wi)
            eos_on = first_eos(ni)
            target = oi[: eos_off + 1] if eos_off >= 0 else oi
            target_w2 = wi[: eos_w2 + 1] if eos_w2 >= 0 else wi
            eq_off_w2, d_off_w2 = compare_one(oi, wi)
            eq_on_off, d_on_off = compare_one(ni, target)
            eq_on_w2, d_on_w2 = compare_one(ni, target_w2)
            moff = metrics(W3 / f"{off_tag}.metrics.txt")
            mon = metrics(W3 / f"{on_tag}.metrics.txt")
            if eos_off >= 0:
                expected_block_forward = ((eos_off // 32) + 1) * 32
            else:
                expected_block_forward = len(wo["step_tokens"])
            nf_off = len(w3o["step_tokens"])
            nf_on = len(w3n["step_tokens"])
            row = {
                "prompt": id,
                "off_hash": token_hash(oi),
                "on_hash": token_hash(ni),
                "w2_hash": token_hash(wi),
                "off_len": len(oi),
                "on_len": len(ni),
                "w2_len": len(wi),
                "first_eos_off": eos_off,
                "first_eos_on": eos_on,
                "first_eos_w2": eos_w2,
                "first_eos_block": w3n.get("first_eos_block"),
                "early_stopped": w3n.get("early_stopped"),
                "off_equals_w2": eq_off_w2,
                "off_w2_first_diff": d_off_w2,
                "on_equals_off_prefix": eq_on_off,
                "on_off_first_diff": d_on_off,
                "on_equals_w2_prefix": eq_on_w2,
                "on_w2_first_diff": d_on_w2,
                "on_ends_with_eos": (ni[-1] == 2) if eos_off >= 0 else None,
                "on_has_no_token_after_eos": len(ni) == len(target),
                "on_n_forward": nf_on,
                "off_n_forward": nf_off,
                "expected_block_forward": expected_block_forward,
                "n_forward_ok": nf_on == expected_block_forward,
                "on_rc": int(mon["rc"]),
                "off_rc": int(moff["rc"]),
                "on_peak_swap_kb": int(mon["peak_swap_kb"]),
                "off_peak_swap_kb": int(moff["peak_swap_kb"]),
                "swap_ok": int(mon["peak_swap_kb"]) <= SWAP_GUARD_KB and int(moff["peak_swap_kb"]) <= SWAP_GUARD_KB,
                "on_total_ms": total_ms(W3 / f"{on_tag}.log"),
                "off_total_ms": total_ms(W3 / f"{off_tag}.log"),
                "on_wall_ms": int(mon["wall_ms"]),
                "off_wall_ms": int(moff["wall_ms"]),
                "on_n_output_tokens": w3n.get("n_output_tokens"),
                "off_n_output_tokens": w3o.get("n_output_tokens"),
            }
            rows.append(row)
        out["sets"][set_name] = rows
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for set_name, rows in out["sets"].items():
        print("=== set", set_name, "===")
        for r in rows:
            print(r["prompt"], "off==w2", r["off_equals_w2"], "on==off_prefix", r["on_equals_off_prefix"],
                  "on==w2_prefix", r["on_equals_w2_prefix"], "eos", r["first_eos_off"],
                  "fwd", r["off_n_forward"], r["on_n_forward"], "len", r["off_len"], r["on_len"],
                  "swap", r["off_peak_swap_kb"], r["on_peak_swap_kb"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
