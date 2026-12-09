#!/usr/bin/env python3
"""Convert the Oasis DiT (and VAE) safetensors to GGUF for the ggml port.

Layout rules, chosen so the C++ graph needs no runtime transposes:
  - every 2D weight is stored transposed, [in, out], which is what ggml_mul_mat wants;
  - the patch embed Conv2d(16, 1024, 2, 2) is reshaped to [1024, 64] then transposed,
    with the K index ordered c*4 + kh*2 + kw;
  - biases are stored as [out];
  - the rotary frequency vectors are shared parameters in the reference, so they are
    stored once at the top level and the per block duplicates are checked for equality.

Usage:
    python convert_oasis.py --safetensors dit.safetensors --out oasis-dit-f16.gguf
    python convert_oasis.py --safetensors dit.safetensors --out oasis-dit-f32.gguf \
        --dtype f32
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
import gguf  # noqa: E402

ARCH = "oasis"

# The reference shares one rotary module across all blocks, so state_dict lists the same
# parameter once at the top level and once per block under the module that uses it.
SHARED_ROTARY = {
    "spatial_rotary_emb.freqs": "s_attn.rotary_emb.freqs",
    "temporal_rotary_emb.freqs": "t_attn.rotary_emb.freqs",
}


def load_state_dict(path):
    from safetensors.torch import load_file
    sd = load_file(path)
    return {k: v.numpy() for k, v in sd.items()}


def dedup_shared(sd):
    """Drop the per block copies of a shared rotary parameter after an equality check."""
    out = dict(sd)
    for top, suffix in SHARED_ROTARY.items():
        ref = sd[top]
        for key in [k for k in out if k.startswith("blocks.") and k.endswith(suffix)]:
            copy = out.pop(key)
            if copy.shape != ref.shape or not np.array_equal(copy, ref):
                raise SystemExit(f"{key} differs from {top}")
    return out


def to_ggml(name, a, dtype):
    """Map a reference tensor to its ggml layout and storage type.

    The writer reverses the numpy shape into ggml ne, so a torch (out, in) weight lands
    as ne = [in, out], which is what ggml_mul_mat expects. Only the patch embed conv
    needs a real reorder, to put the K index in pair * in_channels + channel order.
    """
    if a.ndim <= 1:
        return a.astype(np.float32)
    if a.ndim == 4:
        o, c, kh, kw = a.shape
        a = a.reshape(o, c, kh * kw).transpose(0, 2, 1).reshape(o, kh * kw * c)
    a = np.ascontiguousarray(a)
    return a.astype(np.float16 if dtype == "f16" else np.float32)


def find(sd, key):
    if key not in sd:
        raise SystemExit(f"missing tensor {key}")
    return sd[key]


def ggml_dtype(ndim, dtype):
    """Storage type of one tensor. Biases and rope frequency tables stay f32."""
    if ndim <= 1 or dtype == "f32":
        return gguf.GGMLQuantizationType.F32
    return gguf.GGMLQuantizationType.F16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--name", default="Oasis 500M")
    ap.add_argument("--variant", default="")
    args = ap.parse_args()

    sd = dedup_shared(load_state_dict(args.safetensors))

    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    hidden = int(find(sd, "t_embedder.mlp.0.weight").shape[0])
    ff = int(find(sd, "blocks.0.s_mlp.fc1.weight").shape[0])
    conv = find(sd, "x_embedder.proj.weight")
    patch, in_ch = int(conv.shape[2]), int(conv.shape[1])
    n_spatial_freq = int(find(sd, "spatial_rotary_emb.freqs").shape[0])
    n_temporal_freq = int(find(sd, "temporal_rotary_emb.freqs").shape[0])
    head_dim = 2 * n_temporal_freq
    n_head = hidden // head_dim
    if int(find(sd, "blocks.0.s_attn.to_qkv.weight").shape[0]) != 3 * hidden:
        raise SystemExit("qkv out features are not 3 * hidden")
    if n_head * head_dim != hidden:
        raise SystemExit(f"head_dim {head_dim} x heads {n_head} != hidden {hidden}")

    writer = gguf.GGUFWriter(args.out, ARCH)
    writer.add_name(args.name)
    writer.add_string("oasis.variant", args.variant or args.dtype)
    writer.add_uint32("oasis.dit.block_count", depth)
    writer.add_uint32("oasis.dit.embedding_length", hidden)
    writer.add_uint32("oasis.dit.feed_forward_length", ff)
    writer.add_uint32("oasis.dit.attention.head_count", n_head)
    writer.add_uint32("oasis.dit.attention.head_dim", head_dim)
    writer.add_uint32("oasis.dit.patch_size", patch)
    writer.add_uint32("oasis.dit.in_channels", in_ch)
    writer.add_uint32("oasis.dit.latent_height", 18)
    writer.add_uint32("oasis.dit.latent_width", 32)
    writer.add_uint32("oasis.dit.external_cond_dim", int(find(sd, "external_cond.weight").shape[1]))
    writer.add_uint32("oasis.dit.timestep.frequency_embedding_size",
                      int(find(sd, "t_embedder.mlp.0.weight").shape[1]))
    writer.add_uint32("oasis.dit.timestep.max_period", 10000)
    writer.add_uint32("oasis.dit.rope.spatial.freq_count", n_spatial_freq)
    writer.add_uint32("oasis.dit.rope.temporal.freq_count", n_temporal_freq)
    writer.add_float32("oasis.dit.layer_norm_epsilon", 1e-6)

    count = 0
    for name in sorted(sd):
        data = to_ggml(name, sd[name], args.dtype)
        writer.add_tensor(f"dit.{name}", data, raw_dtype=ggml_dtype(sd[name].ndim, args.dtype))
        count += 1
    report = {
        "out": args.out,
        "dtype": args.dtype,
        "tensors": count,
        "depth": depth,
        "hidden": hidden,
        "feed_forward": ff,
        "patch_size": patch,
        "in_channels": in_ch,
        "head_count": n_head,
        "head_dim": head_dim,
        "spatial_freqs": n_spatial_freq,
        "temporal_freqs": n_temporal_freq,
    }

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    report["bytes"] = os.path.getsize(args.out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
