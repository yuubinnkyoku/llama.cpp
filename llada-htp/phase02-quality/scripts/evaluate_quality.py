#!/usr/bin/env python3
"""Mechanical collapse measurements for W2 generated token sequences."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from transformers import AutoTokenizer

THRESHOLDS = {
    "repeated_block_count": 3,
    "same_token_run": 5,
    "word_join_overlap_chars": 1,
}


def token_pieces(tokenizer, ids):
    return [
        tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for tid in ids
    ]


def metrics(ids, tokenizer):
    n = len(ids)
    max_same_run = 0
    cur = 0
    last = None
    for tid in ids:
        cur = cur + 1 if tid == last else 1
        max_same_run = max(max_same_run, cur)
        last = tid

    # Consecutive copies of any short block (period 1..8).
    max_repeated_block_count = 0
    max_repeated_alpha_block_count = 0
    repeated_block_details = []
    for period in range(1, 9):
        for start in range(0, n - 2 * period + 1):
            reps = 1
            while (
                start + (reps + 1) * period <= n
                and ids[start : start + period] == ids[start + reps * period : start + (reps + 1) * period]
            ):
                reps += 1
            if reps >= 2:
                if reps > max_repeated_block_count:
                    max_repeated_block_count = reps
                has_alpha = any(
                    ch.isalpha()
                    for ch in tokenizer.decode(ids[start : start + period], skip_special_tokens=False)
                )
                if has_alpha and reps > max_repeated_alpha_block_count:
                    max_repeated_alpha_block_count = reps
                if len(repeated_block_details) < 20:
                    repeated_block_details.append(
                        {"start": start, "period": period, "copies": reps, "has_alpha": has_alpha}
                    )

    repeated_3gram_positions = sum(
        1 for i in range(0, n - 5) if ids[i : i + 3] == ids[i + 3 : i + 6]
    )

    pieces = token_pieces(tokenizer, ids)
    joins = []
    for i in range(n - 1):
        a = pieces[i].lstrip(" ")
        b = pieces[i + 1].lstrip(" ")
        # A leading space starts a new word. Only inspect subword continuations.
        if pieces[i + 1].startswith(" "):
            continue
        if len(a) < 3 or len(b) < 3:
            continue
        for k in range(min(8, len(a), len(b)), THRESHOLDS["word_join_overlap_chars"] - 1, -1):
            if a[-k:].lower() == b[:k].lower() and a[-k:].isalpha() and b[:k].isalpha():
                joins.append({"index": i, "a": pieces[i], "b": pieces[i + 1], "overlap": a[-k:]})
                break

    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    flags = []
    if max_repeated_alpha_block_count >= THRESHOLDS["repeated_block_count"]:
        flags.append("repeated_block")
    if max_same_run >= THRESHOLDS["same_token_run"]:
        flags.append("same_token_run")
    if joins:
        flags.append("word_join")
    machine_verdict = "collapsed" if ("repeated_block" in flags or "same_token_run" in flags) else (
        "damaged" if flags else "natural"
    )

    return {
        "n_tokens": n,
        "text": text,
        "max_same_token_run": max_same_run,
        "max_repeated_block_count": max_repeated_block_count,
        "max_repeated_alpha_block_count": max_repeated_alpha_block_count,
        "repeated_3gram_positions": repeated_3gram_positions,
        "repeated_block_details": repeated_block_details,
        "word_join_count": len(joins),
        "word_join_examples": joins[:10],
        "flags": flags,
        "machine_verdict": machine_verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pattern", default="*.json")
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    out = {"thresholds": THRESHOLDS, "runs": {}}
    for p in sorted(args.results_dir.glob(args.pattern)):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "output_tokens" not in data or "n_input" not in data:
            continue
        ids = data["output_tokens"][data["n_input"] :]
        m = metrics(ids, tokenizer)
        m["input_sha256"] = data.get("input_sha256")
        m["n_input"] = data["n_input"]
        out["runs"][p.stem] = m
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, m in out["runs"].items():
        print(name, m["machine_verdict"], "same_run", m["max_same_token_run"],
              "repeat", m["max_repeated_block_count"], "join", m["word_join_count"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
