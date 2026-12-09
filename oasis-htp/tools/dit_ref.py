"""Dump one DiT forward per window length as parity artifacts for the ggml port.

Weights come from the same deterministic random stream as reference_run.py, or from a
safetensors file once the gated checkpoint is available. Inputs, output and every block
are written as raw float32 files with shapes and hashes in manifest.json, so the C++
side needs no tensor library.

Usage:
    python dit_ref.py --ref-dir D:/tmp/oasis-w0/ref --out D:/tmp/oasis-w1/ditref \
        --weights-out D:/tmp/oasis-w1/weights --frames 2,4,8

    python dit_ref.py --ref-dir <open_oasis_master> --out <dir> \
        --weights D:/models/oasis-500m/oasis500m.safetensors --frames 2
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_run import (  # noqa: E402
    build,
    log,
    normal_stream,
    randomize_model,
    sha256_bytes,
    synth_actions,
)

LATENT_C, LATENT_H, LATENT_W = 16, 18, 32
CODE_FILES = ("dit.py", "attention.py", "embeddings.py", "rotary_embedding_torch.py")


def write_tensor(path, t, index):
    a = t.detach().float().contiguous().numpy().astype(np.float32)
    a.tofile(path)
    index[os.path.basename(path)] = {
        "shape": list(a.shape),
        "sha256": sha256_bytes(a.tobytes()),
        "abs_max": float(np.abs(a).max()),
        "mean": float(a.mean()),
        "std": float(a.std()),
    }


def make_inputs(frames, seed):
    """Latent window, per frame t and actions, all deterministic."""
    x = normal_stream(seed + 11, frames * LATENT_C * LATENT_H * LATENT_W)
    x = torch.from_numpy(x.reshape(1, frames, LATENT_C, LATENT_H, LATENT_W).copy())
    t = torch.from_numpy(np.linspace(999.0, 0.0, frames, dtype=np.float32))
    acts = synth_actions(frames, seed)
    return x, t.unsqueeze(0), acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=os.environ.get("OASIS_REF", ""))
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="2,4,8")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--weights", default="")
    ap.add_argument("--weights-out", default="")
    args = ap.parse_args()

    if not args.ref_dir:
        ap.error("--ref-dir or OASIS_REF is required")
    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} exists and is not empty; pick a new directory")
    os.makedirs(args.out, exist_ok=True)

    dit, _, _ = build(args.seed, args.ref_dir, args.weights or None, None, False)
    derived = []
    if not args.weights:
        _, derived = randomize_model(dit, args.seed, "dit")

    weight_file = None
    if args.weights_out:
        os.makedirs(args.weights_out, exist_ok=True)
        from safetensors.torch import save_file
        weight_file = os.path.join(args.weights_out, "dit.safetensors")
        sd = {k: v.detach().clone().contiguous() for k, v in dit.state_dict().items()}
        save_file(sd, weight_file)
        log(f"weights: {weight_file} ({os.path.getsize(weight_file)/2**30:.2f} GiB)")
    elif args.weights:
        weight_file = args.weights

    captured = {}

    def watch(name, module):
        # clone: the reference adds external_cond in place on the t_embedder output
        module.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__(name, out.detach().clone()))

    watch("x_embedder", dit.x_embedder)
    watch("t_embedder", dit.t_embedder)
    watch("external_cond", dit.external_cond)
    watch("final_layer", dit.final_layer)
    for i, block in enumerate(dit.blocks):
        watch(f"blocks.{i:02d}", block)
    for name in ("s_attn", "s_mlp", "t_attn", "t_mlp"):
        watch(f"blocks.00.{name}", getattr(dit.blocks[0], name))

    manifest = {
        "kind": "dit-forward",
        "seed": args.seed,
        "torch": torch.__version__,
        "weights": os.path.basename(weight_file) if weight_file else "random-init",
        "weights_sha256": sha256_bytes(open(weight_file, "rb").read()) if weight_file else None,
        "config": {
            "patch_size": dit.patch_size,
            "in_channels": dit.in_channels,
            "hidden_size": dit.blocks[0].s_attn.to_qkv.out_features // 3,
            "depth": len(dit.blocks),
            "heads": dit.num_heads,
            "latent": [LATENT_C, LATENT_H, LATENT_W],
            "external_cond_dim": dit.external_cond.in_features,
        },
        "derived_state": derived,
        "ref_code_sha256": {
            f: sha256_bytes(open(os.path.join(args.ref_dir, f), "rb").read())
            for f in CODE_FILES
        },
        "cases": {},
    }

    for frames in (int(v) for v in args.frames.split(",")):
        case_dir = os.path.join(args.out, f"T{frames:02d}")
        os.makedirs(os.path.join(case_dir, "in"), exist_ok=True)
        os.makedirs(os.path.join(case_dir, "inter"), exist_ok=True)

        x, t, acts = make_inputs(frames, args.seed)
        captured.clear()
        with torch.no_grad():
            v = dit(x, t, acts)
        if float(v.abs().max()) == 0.0:
            raise SystemExit("v is all zero; the weights are degenerate")

        index = {}
        write_tensor(os.path.join(case_dir, "in", "x.bin"), x, index)
        write_tensor(os.path.join(case_dir, "in", "t.bin"), t, index)
        write_tensor(os.path.join(case_dir, "in", "actions.bin"), acts, index)
        write_tensor(os.path.join(case_dir, "out.bin"), v, index)
        for name, tensor in captured.items():
            write_tensor(os.path.join(case_dir, "inter", f"{name}.bin"), tensor, index)

        manifest["cases"][f"T{frames}"] = {"files": index}
        log(f"T={frames}: v abs_max {float(v.abs().max()):.4f} "
            f"sha256 {index['out.bin']['sha256'][:16]}")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    log(f"manifest: {os.path.join(args.out, 'manifest.json')}")


if __name__ == "__main__":
    main()
