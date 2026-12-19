#!/usr/bin/env python3
"""Run the ML-GSAI/LLaDA reference generate() and compare CLI token IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def sha_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def load_mmap_model(model_class, model_dir: Path):
    """Load BF16 parameters directly from read-only safetensors mmap storage."""
    from accelerate import init_empty_weights

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = model_class(config)

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    state = {}
    mmap_handles = []
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    for shard_name in sorted(set(index["weight_map"].values())):
        file_obj = (model_dir / shard_name).open("rb")
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        mmap_handles.append((file_obj, mm))
        header_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + header_len])
        data_start = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            begin, end = info["data_offsets"]
            dtype = dtypes[info["dtype"]]
            n_elements = (end - begin) // torch.empty((), dtype=dtype).element_size()
            state[name] = torch.frombuffer(
                mm, dtype=dtype, count=n_elements, offset=data_start + begin
            ).reshape(info["shape"])
    incompatible = model.load_state_dict(state, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"state dict mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )
    meta_buffers = [name for name, buf in model.named_buffers() if buf.device.type == "meta"]
    if meta_buffers:
        raise RuntimeError(f"buffers still on meta device: {meta_buffers}")
    model.tie_weights()
    # The tensors point into the safetensors mappings; keep files and mappings alive.
    model._mmap_handles = mmap_handles
    return model.eval()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-repo", type=Path, required=True)
    parser.add_argument("--prompt-json", type=Path, required=True)
    parser.add_argument("--prompt-id", required=True)
    parser.add_argument("--gen-length", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cli-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    sys.path.insert(0, str(args.reference_repo))
    from generate import generate as reference_generate

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    prompt_records = json.loads(args.prompt_json.read_text(encoding="utf-8"))
    record = next(r for r in prompt_records if r["id"] == args.prompt_id)
    prompt_ids = record["prompt_token_ids"]
    n_input = len(prompt_ids)
    seq_len = n_input + args.gen_length
    if seq_len % args.block_length != 0:
        raise ValueError("prompt plus generated length must be a multiple of block_length")
    if args.steps % (args.gen_length // args.block_length) != 0:
        raise ValueError("steps must be divisible by the generation block count")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rendered = tokenizer.apply_chat_template(
        record["messages"], add_generation_prompt=True, tokenize=False
    )
    check_ids = tokenizer(rendered, add_special_tokens=False).input_ids
    if check_ids != prompt_ids:
        raise ValueError("saved prompt token IDs do not match tokenizer output")

    print("loading model", flush=True)
    load_start = time.time()
    tied_weight_shim = None
    try:
        model_class = get_class_from_dynamic_module(
            "modeling_illada.ILLaDAForCausalLM", str(args.model), local_files_only=True
        )
        if hasattr(model_class, "get_expanded_tied_weights_keys") and isinstance(
            model_class._tied_weights_keys, (list, tuple)
        ):
            # The released custom model uses the legacy list form. Transformers
            # 5.x expects the target-to-source mapping form in get_expanded_tied_weights_keys().
            model_class._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
            tied_weight_shim = "list-to-dict"
        model = load_mmap_model(model_class, args.model)
    except Exception as exc:
        print(f"dynamic class loader failed: {type(exc).__name__}: {exc}", flush=True)
        model = AutoModel.from_pretrained(
            args.model, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
    print(f"model loaded in {time.time() - load_start:.1f}s", flush=True)
    tied_embedding_is_shared = model.lm_head.weight is model.model.embed_tokens.weight
    print(f"tied_weight_shim={tied_weight_shim} tied_embedding_is_shared={tied_embedding_is_shared}", flush=True)

    forward_stats: list[dict] = []
    step_records: list[dict] = []
    original_topk = torch.topk
    original_forward_hook = None

    def forward_hook(module, inputs, output):
        logits = output.logits if hasattr(output, "logits") else output[0]
        topv, topi = original_topk(logits[0].detach(), 2, dim=-1)
        forward_stats.append({
            "top1_token": topi[:, 0].detach().cpu().tolist(),
            "top1_logit": topv[:, 0].detach().float().cpu().tolist(),
            "top2_logit": topv[:, 1].detach().float().cpu().tolist(),
        })

    def traced_topk(input, *topk_args, **topk_kwargs):
        result = original_topk(input, *topk_args, **topk_kwargs)
        if (
            isinstance(input, torch.Tensor)
            and input.ndim == 1
            and input.numel() == seq_len
            and len(step_records) < args.steps
        ):
            step_records.append({
                "selected_positions": result.indices.detach().cpu().tolist(),
                "selected_confidence": result.values.detach().float().cpu().tolist(),
            })
        return result

    original_forward_hook = model.register_forward_hook(forward_hook)
    torch.topk = traced_topk
    gen_start = time.time()
    try:
        with torch.inference_mode():
            out = reference_generate(
                model,
                torch.tensor([prompt_ids], dtype=torch.long),
                steps=args.steps,
                gen_length=args.gen_length,
                block_length=args.block_length,
                temperature=0.0,
                cfg_scale=0.0,
                remasking="low_confidence",
                mask_id=5,
            )
    finally:
        torch.topk = original_topk
        original_forward_hook.remove()

    gen_seconds = time.time() - gen_start
    print(f"reference generation finished in {gen_seconds:.1f}s", flush=True)

    generated = out[0, n_input:].detach().cpu().tolist()
    if len(forward_stats) != len(step_records) or len(step_records) != args.steps:
        raise RuntimeError(
            f"trace length mismatch: forward={len(forward_stats)} "
            f"topk={len(step_records)} expected={args.steps}"
        )

    # Rebuild x after each step from the hooked top-1 tokens and verify it
    # against the unmodified reference output.
    state = prompt_ids + [5] * args.gen_length
    per_block = args.steps // (args.gen_length // args.block_length)
    for step_index, step in enumerate(step_records):
        after = list(state)
        selected = step["selected_positions"]
        top1 = forward_stats[step_index]["top1_token"]
        for pos in selected:
            if after[pos] != 5:
                raise RuntimeError(f"step {step_index}: selected non-mask position {pos}")
            after[pos] = top1[pos]
        state = after
        step["index"] = step_index
        step["block_index"] = step_index // per_block
        step["step_in_block"] = step_index % per_block
        step["selected_tokens"] = [top1[pos] for pos in selected]
        step["top2_at_selected"] = [
            {
                "position": pos,
                "top1_token": top1[pos],
                "top1_logit": forward_stats[step_index]["top1_logit"][pos],
                "top2_logit": forward_stats[step_index]["top2_logit"][pos],
                "gap": forward_stats[step_index]["top1_logit"][pos]
                       - forward_stats[step_index]["top2_logit"][pos],
            }
            for pos in selected
        ]
        step["state_after"] = list(state)
    if state[n_input:] != generated:
        raise RuntimeError("reconstructed reference state does not equal reference output")

    result = {
        "reference": {
            "repo_url": "https://github.com/ML-GSAI/LLaDA",
            "repo_commit": "9182493720ed723ef8031210d85959364e51cbe0",
            "model": str(args.model),
            "model_revision": "5769f049224b2cff61106ebce0429ede5deeb434",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "torch_dtype": "bfloat16",
            "device": "cpu",
            "tied_weight_shim": tied_weight_shim,
            "tied_embedding_is_shared": tied_embedding_is_shared,
            "seed": args.seed,
            "prompt_id": args.prompt_id,
            "prompt_tokens_sha256": sha_tokens(prompt_ids),
            "n_input": n_input,
            "steps": args.steps,
            "gen_length": args.gen_length,
            "block_length": args.block_length,
            "temperature": 0.0,
            "cfg_scale": 0.0,
            "remasking": "low_confidence",
            "mask_id": 5,
            "generated_tokens": generated,
            "generated_tokens_sha256": sha_tokens(generated),
            "full_tokens_sha256": sha_tokens(out[0].detach().cpu().tolist()),
            "generation_seconds": gen_seconds,
            "steps_trace": step_records,
        }
    }

    if args.cli_json is not None:
        cli = json.loads(args.cli_json.read_text(encoding="utf-8"))
        cli_generated = cli["output_tokens"][cli["n_input"]:]
        comparison = {
            "cli_json": str(args.cli_json),
            "prompt_tokens_equal": cli["input_tokens"] == prompt_ids,
            "generated_tokens_equal": cli_generated == generated,
            "cli_n_generated": len(cli_generated),
            "reference_n_generated": len(generated),
            "first_generated_difference_index": None,
            "first_different_step": None,
            "diverging_positions": [],
        }
        if cli_generated != generated:
            for i, (a, b) in enumerate(zip(cli_generated, generated)):
                if a != b:
                    comparison["first_generated_difference_index"] = i
                    break
            else:
                comparison["first_generated_difference_index"] = min(len(cli_generated), len(generated))

            cli_step_tokens = cli.get("step_tokens")
            if cli_step_tokens:
                for step in step_records:
                    idx = step["index"]
                    if idx + 1 >= len(cli_step_tokens):
                        break
                    cli_after = cli_step_tokens[idx + 1]
                    if cli_after != step["state_after"]:
                        comparison["first_different_step"] = idx
                        comparison["diverging_positions"] = [
                            pos for pos in range(seq_len)
                            if cli_after[pos] != step["state_after"][pos]
                        ]
                        comparison["first_different_step_top2"] = [
                            item for item in step["top2_at_selected"]
                            if item["position"] in comparison["diverging_positions"]
                        ]
                        break
            if comparison["first_different_step"] is not None:
                idx = comparison["first_different_step"]
                comparison["reference_step_after_at_divergence"] = step_records[idx]["state_after"]
                comparison["cli_step_after_at_divergence"] = cli_step_tokens[idx + 1]
        result["comparison"] = comparison

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("reference_sha256", result["reference"]["generated_tokens_sha256"])
    if args.cli_json is not None:
        print("comparison", json.dumps(result["comparison"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
