#!/usr/bin/env python3
"""Render fixed W0 prompts and record their token IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


PROMPTS = [
    {
        "id": "math",
        "content": "What is 17 + 25? Answer with only the number. The answer should be short and clear.",
    },
    {
        "id": "code",
        "content": "Write a Python function named add that returns the sum of two integers. Reply briefly. It should be easy to read.",
    },
    {
        "id": "chat",
        "content": "Say hello in one short sentence. Please answer concisely. Give only the final answer. Do not use Markdown.",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    records = []
    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt["content"]}]
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        if len(ids) % 32 != 0:
            raise ValueError(f"{prompt['id']}: prompt length {len(ids)} is not a multiple of 32")
        records.append({
            "id": prompt["id"],
            "content": prompt["content"],
            "messages": messages,
            "rendered_prompt": rendered,
            "prompt_token_ids": ids,
            "n_input": len(ids),
            "token_ids_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(record["id"], record["n_input"], record["token_ids_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
