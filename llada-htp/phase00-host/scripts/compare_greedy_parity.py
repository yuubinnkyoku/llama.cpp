#!/usr/bin/env python3
"""Compare a greedy CLI token-probe record with the reference step trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def token_sha256(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_json", type=Path)
    parser.add_argument("cli_json", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    ref_root = json.loads(args.reference_json.read_text(encoding="utf-8"))
    ref = ref_root["reference"]
    cli = json.loads(args.cli_json.read_text(encoding="utf-8"))

    cli_gen = cli["output_tokens"][cli["n_input"]:]
    ref_gen = ref["generated_tokens"]
    result = {
        "cli_json": str(args.cli_json),
        "reference_json": str(args.reference_json),
        "cli_greedy": cli.get("greedy"),
        "prompt_tokens_equal": token_sha256(cli["input_tokens"]) == ref["prompt_tokens_sha256"],
        "generated_tokens_equal": cli_gen == ref_gen,
        "cli_generated_tokens_sha256": token_sha256(cli_gen),
        "reference_generated_tokens_sha256": ref["generated_tokens_sha256"],
        "n_cli_generated": len(cli_gen),
        "n_reference_generated": len(ref_gen),
        "step_trace_position_token_equal": True,
        "step_trace_state_equal": True,
        "confidence_exact_equal": True,
        "confidence_max_abs_diff": 0.0,
        "confidence_max_abs_diff_location": None,
        "top1_logit_max_abs_diff": 0.0,
        "top2_logit_max_abs_diff": 0.0,
        "details": [],
    }

    ref_steps = ref["steps_trace"]
    cli_steps = cli.get("greedy_selections", [])
    cli_states = cli.get("step_tokens", [])
    result["n_reference_steps"] = len(ref_steps)
    result["n_cli_selection_steps"] = len(cli_steps)
    result["n_cli_state_snapshots"] = len(cli_states)

    if len(ref_steps) != len(cli_steps):
        result["step_trace_position_token_equal"] = False

    for index, ref_step in enumerate(ref_steps):
        detail = {"step": index}
        if index >= len(cli_steps):
            result["step_trace_position_token_equal"] = False
            detail["missing_cli_selection"] = True
            result["details"].append(detail)
            continue

        cli_step = cli_steps[index]
        positions_equal = ref_step["selected_positions"] == cli_step["positions"]
        tokens_equal = ref_step["selected_tokens"] == cli_step["tokens"]
        detail["positions_equal"] = positions_equal
        detail["tokens_equal"] = tokens_equal

        if not positions_equal or not tokens_equal:
            result["step_trace_position_token_equal"] = False

        ref_conf = ref_step["selected_confidence"]
        cli_conf = cli_step["confidences"]
        if len(ref_conf) != len(cli_conf):
            result["step_trace_position_token_equal"] = False
            detail["confidence_length_mismatch"] = [len(ref_conf), len(cli_conf)]
        else:
            for i, (r, c) in enumerate(zip(ref_conf, cli_conf)):
                diff = abs(r - c)
                if diff != 0:
                    result["confidence_exact_equal"] = False
                if diff > result["confidence_max_abs_diff"]:
                    result["confidence_max_abs_diff"] = diff
                    result["confidence_max_abs_diff_location"] = {
                        "step": index,
                        "position": ref_step["selected_positions"][i],
                        "reference": r,
                        "cli": c,
                    }
                for field, ref_field in (("top1_logits", "top1_logit"), ("top2_logits", "top2_logit")):
                    rd = ref_step["top2_at_selected"][i][ref_field]
                    cd = cli_step[field][i]
                    ad = abs(rd - cd)
                    key = "top1_logit_max_abs_diff" if field == "top1_logits" else "top2_logit_max_abs_diff"
                    if ad > result[key]:
                        result[key] = ad
            detail["confidence_max_abs_diff"] = max(
                (abs(r - c) for r, c in zip(ref_conf, cli_conf)), default=0.0
            )

        if index + 1 < len(cli_states):
            state_equal = cli_states[index + 1] == ref_step["state_after"]
        else:
            state_equal = False
        detail["state_after_equal"] = state_equal
        if not state_equal:
            result["step_trace_state_equal"] = False
        result["details"].append(detail)

    result["pass"] = (
        result["cli_greedy"] is True
        and result["prompt_tokens_equal"]
        and result["generated_tokens_equal"]
        and result["step_trace_position_token_equal"]
        and result["step_trace_state_equal"]
        # Confidence is stored as BF16 in the reference and F32 in llama.cpp.
        # Report the numeric difference rather than hiding it behind a boolean.
        and result["confidence_exact_equal"]
    )

    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
