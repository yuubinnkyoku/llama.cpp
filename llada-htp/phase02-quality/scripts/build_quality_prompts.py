#!/usr/bin/env python3
"""Build the fixed W2 eight-prompt quality set from the W0 originals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
W0_PROMPTS = ROOT / "phase00-host" / "prompts" / "three-prompts.json"
OUT = ROOT / "phase02-quality" / "prompts" / "quality-prompts.json"
MODEL = Path(r"D:\llada-w0\models\iLLaDA-8B-Instruct-hf")

NEW_PROMPTS = [
    {
        "id": "math2",
        "category": "arithmetic",
        "content": "What is 37 times 46? Answer with only the number. The answer should be short and clear.",
    },
    {
        "id": "explain1",
        "category": "explanation",
        "content": "Why is the sky blue? Explain briefly in two or three short sentences. The answer should be short and clear please.",
    },
    {
        "id": "dialogue2",
        "category": "dialogue",
        "content": "I missed my train. What should I do next? Answer in two or three short sentences. Be clear and concise.",
    },
    {
        "id": "code2",
        "category": "code",
        "content": "Write a Python one-liner that reverses a string. Reply with the code only. Be clear and concise please.",
    },
    {
        "id": "knowledge1",
        "category": "knowledge",
        "content": "What is the capital of France? Answer with only the city name. The final answer should be short and clear please.",
    },
]


def tokens_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True)
    original = json.loads(W0_PROMPTS.read_text(encoding="utf-8"))
    original_categories = {"math": "arithmetic", "code": "code", "chat": "dialogue"}
    records = []

    for rec in original:
        item = dict(rec)
        item["category"] = original_categories[rec["id"]]
        records.append(item)

    for item in NEW_PROMPTS:
        messages = [{"role": "user", "content": item["content"]}]
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        rec = dict(item)
        rec.update(
            messages=messages,
            rendered_prompt=rendered,
            prompt_token_ids=ids,
            n_input=len(ids),
            token_ids_sha256=tokens_sha(ids),
        )
        records.append(rec)

    bad = [(r["id"], r["n_input"]) for r in records if r["n_input"] != 32]
    if bad:
        raise SystemExit(f"all W2 prompts must have 32 tokens for -ub 96: {bad}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} prompts to {OUT}")
    for rec in records:
        print(rec["id"], rec["category"], rec["n_input"], rec["token_ids_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
