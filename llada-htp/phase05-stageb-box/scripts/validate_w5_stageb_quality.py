#!/usr/bin/env python3
"""Mechanical W2-style flags for W5 Stage B k=3,5,2 outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase02-quality" / "scripts"))
from evaluate_quality import metrics  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

RES = Path(r"D:\llada-w0\device\w5-stageb-results-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
OUT = EV / "w5-20261222-stageb-quality.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]


def main():
    tok = AutoTokenizer.from_pretrained(r"D:\llada-w0\models\iLLaDA-8B-Instruct-hf", trust_remote_code=True)
    out = {}
    for k in [2, 3, 5]:
        rows = {}
        for id in IDS:
            d = json.loads((RES / f"w5_20261222_stageb_k{k}_r1_{id}.json").read_text())
            m = metrics(d["output_tokens"][d["n_input"] :], tok)
            rows[id] = {x: m[x] for x in (
                "machine_verdict", "flags", "max_same_token_run", "max_repeated_block_count",
                "max_repeated_alpha_block_count", "word_join_count", "text"
            )}
        out[str(k)] = rows
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k in out:
        print("k", k, {i: out[k][i]["machine_verdict"] for i in IDS})


if __name__ == "__main__":
    main()
