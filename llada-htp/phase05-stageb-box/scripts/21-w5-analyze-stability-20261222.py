#!/usr/bin/env python3
"""Analyze W5 Task A: block transfer counts and masked-prediction stability."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
BLOCK = 32
HOST = Path(r"D:\llada-w0\logs")
DEVICE = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\llada-htp\phase04-speed\evidence\results-w41-20261222")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w5-20261222-stability.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze_one(d):
    blocks = []
    for b in range(4):
        lo, hi = b * BLOCK, (b + 1) * BLOCK
        cands = [x for x in d["greedy_candidates"] if lo <= x["step"] < hi]
        sels = {x["step"]: x["n_tokens"] for x in d["greedy_selections"] if lo <= x["step"] < hi}
        if len(cands) != BLOCK:
            raise ValueError(f"block {b}: expected 32 candidates, got {len(cands)}")
        transfers = [sels.get(lo + i, 0) for i in range(BLOCK)]
        same = []
        for i in range(1, BLOCK):
            prev = dict(zip(cands[i - 1]["positions"], cands[i - 1]["tokens"]))
            cur = cands[i]
            same.append(all(prev.get(p) == tok for p, tok in zip(cur["positions"], cur["tokens"])))
        # same[i-1] is the comparison at block-local step i with the previous step.
        stable_first = next((i + 1 for i, v in enumerate(same) if v), None)
        longest_run = 0
        run = 0
        for v in same:
            run = run + 1 if v else 0
            longest_run = max(longest_run, run)
        def first_krun(k):
            run = 0
            for i, v in enumerate(same):
                run = run + 1 if v else 0
                if run >= k:
                    return i + 1
            return None
        blocks.append({
            "block": b,
            "n_steps": len(cands),
            "initial_mask_count": cands[0]["n_tokens"],
            "final_mask_count": cands[-1]["n_tokens"],
            "transfers": transfers,
            "zero_transfer_steps": sum(1 for x in transfers if x == 0),
            "same_vs_previous": [bool(v) for v in same],
            "stable_first": stable_first,
            "longest_consecutive": longest_run,
            "first_k_run": {str(k): first_krun(k) for k in (2, 3, 5)},
            "mask_at_stable_first": cands[stable_first - 1]["n_tokens"] if stable_first is not None else None,
        })
    return blocks


def main():
    out = {"host_q6_off": {}, "host_iq4xs_off_partial": {}, "device_w41_off_crosscheck": {}}
    for id in IDS:
        q6 = HOST / f"w5_20261222_host_q6_off_{id}.json"
        if not q6.is_file():
            q6 = HOST / f"w3-host-q6-s32-off-{id}.json"
        if q6.is_file():
            out["host_q6_off"][id] = analyze_one(load(q6))
        hp = HOST / f"w5_20261222_host_iq4xs_off_{id}.json"
        if hp.is_file():
            out["host_iq4xs_off_partial"][id] = analyze_one(load(hp))
        dp = DEVICE / f"w41_20261222_off_{id}.json"
        if dp.is_file():
            out["device_w41_off_crosscheck"][id] = analyze_one(load(dp))

    for label in ("host_q6_off", "host_iq4xs_off_partial", "device_w41_off_crosscheck"):
        sets = out[label]
        if not sets:
            continue
        firsts = [b["stable_first"] for blocks in sets.values() for b in blocks]
        early = [x for x in firsts if x is not None and x < 20]
        late = [x for x in firsts if x is not None and x >= 28]
        summary = {
            "blocks": len(firsts),
            "first_before_20": len(early),
            "first_28_or_later": len(late),
            "no_stable": sum(1 for x in firsts if x is None),
            "first_values": firsts,
            "zero_transfer_blocks": sum(1 for blocks in sets.values() for b in blocks if b["zero_transfer_steps"] != 0),
            "first_before_20_by_prompt": {
                id: sum(1 for b in blocks if b["stable_first"] is not None and b["stable_first"] < 20)
                for id, blocks in sets.items()
            },
            "for_k": {},
        }
        for k in (2, 3, 5):
            vals = [b["first_k_run"][str(k)] for blocks in sets.values() for b in blocks]
            summary["for_k"][str(k)] = {
                "before_20": sum(1 for x in vals if x is not None and x < 20),
                "at_or_after_28": sum(1 for x in vals if x is not None and x >= 28),
                "no_run": sum(1 for x in vals if x is None),
            }
        out[label]["_summary"] = summary

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for label in ("host_q6_off", "host_iq4xs_off_partial", "device_w41_off_crosscheck"):
        if not out[label]:
            continue
        print("===", label)
        for id, blocks in out[label].items():
            if id == "_summary":
                continue
            print(id, [(b["stable_first"], b["longest_consecutive"]) for b in blocks])
        print(json.dumps(out[label]["_summary"], indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
