#!/usr/bin/env python3
"""Compare token-level snapshots from two token-probe runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def token_sha256(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    a = json.loads(args.run_a.read_text(encoding="utf-8"))
    b = json.loads(args.run_b.read_text(encoding="utf-8"))
    a_generated = a["output_tokens"][a["n_input"]:]
    b_generated = b["output_tokens"][b["n_input"]:]
    result = {
        "run_a": str(args.run_a),
        "run_b": str(args.run_b),
        "input_tokens_equal": a["input_tokens"] == b["input_tokens"],
        "output_tokens_equal": a["output_tokens"] == b["output_tokens"],
        "generated_tokens_equal": a_generated == b_generated,
        "generated_tokens_a_sha256": token_sha256(a_generated),
        "generated_tokens_b_sha256": token_sha256(b_generated),
        "full_tokens_a_sha256": token_sha256(a["output_tokens"]),
        "full_tokens_b_sha256": token_sha256(b["output_tokens"]),
        "n_input_a": a["n_input"],
        "n_input_b": b["n_input"],
        "n_generated_a": len(a_generated),
        "n_generated_b": len(b_generated),
        "first_difference_index": None,
    }
    if a_generated != b_generated:
        for i, (x, y) in enumerate(zip(a_generated, b_generated)):
            if x != y:
                result["first_difference_index"] = i
                break
        else:
            result["first_difference_index"] = min(len(a_generated), len(b_generated))

    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["input_tokens_equal"] and result["generated_tokens_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
