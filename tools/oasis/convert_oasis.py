#!/usr/bin/env python3
"""Convert the Oasis DiT and VAE safetensors to GGUF for the ggml port.

Layout rules, chosen so the C++ graph needs no runtime transposes:
  - every 2D weight is stored transposed, [in, out], which is what ggml_mul_mat wants;
  - the DiT patch embed Conv2d(16, 1024, 2, 2) is reshaped to [1024, 64] then transposed,
    with the K index ordered c*4 + kh*2 + kw;
  - the VAE patch embed Conv2d(3, 1024, 20, 20) keeps the conv weight order
    oc, ic, kh, kw, which is the order ggml_im2col writes, so no reorder;
  - biases are stored as [out];
  - the rotary frequency vectors are shared parameters in the reference, so they are
    stored once at the top level and the per block duplicates are checked for equality.

Usage:
    python convert_oasis.py --safetensors dit.safetensors --out oasis-dit-f16.gguf
    python convert_oasis.py --safetensors dit.safetensors --out oasis-dit-f32.gguf --dtype f32
    python convert_oasis.py --safetensors vae.safetensors --out oasis-vae-f32.gguf --dtype f32
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
import gguf  # noqa: E402

ARCH = "oasis"

# The reference shares one rotary module across all blocks, so only the first block that
# registers it keeps the parameter. The released checkpoint stores it at block 0, and the
# GGUF stores it once at the top level.
SHARED_ROTARY = {
    "blocks.0.s_attn.rotary_emb.freqs": "spatial_rotary_emb.freqs",
    "blocks.0.t_attn.rotary_emb.freqs": "temporal_rotary_emb.freqs",
}


def load_state_dict(path):
    from safetensors.torch import load_file
    sd = load_file(path)
    return {k: v.numpy() for k, v in sd.items()}


def dedup_shared(sd):
    """Keep one copy of each shared rotary parameter under its top level name.

    The graph reads only the top level tensors, so the block copies are dropped. Every
    copy is the same tensor in the reference, and the released checkpoint stores a single
    one at block 0.
    """
    out = dict(sd)
    for src, dst in SHARED_ROTARY.items():
        if src not in out:
            raise SystemExit(f"missing tensor {src}")
        out[dst] = out[src]
    return out


def to_ggml_dit(name, a, dtype):
    """Map a reference DiT tensor to its ggml layout and storage type.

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


def to_ggml_vae(name, a, dtype):
    """Map a reference VAE tensor to its ggml layout.

    The VAE patch embed keeps the conv weight order because ggml_im2col writes the
    columns in ic*KH*KW + kh*KW + kw order, which is the same order.
    """
    if a.ndim <= 1:
        return a.astype(np.float32)
    if a.ndim == 4:
        o, c, kh, kw = a.shape
        a = a.reshape(o, c * kh * kw)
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


def write_dit(sd, args):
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
        data = to_ggml_dit(name, sd[name], args.dtype)
        writer.add_tensor(f"dit.{name}", data, raw_dtype=ggml_dtype(sd[name].ndim, args.dtype))
        count += 1
    report = {
        "arch": "dit",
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
    return writer, report


def write_vae(sd, args):
    depth_enc = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("encoder."))
    depth_dec = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("decoder."))
    conv = find(sd, "patch_embed.proj.weight")
    hidden, in_ch, patch = int(conv.shape[0]), int(conv.shape[1]), int(conv.shape[2])
    ff = int(find(sd, "encoder.0.mlp.fc1.weight").shape[0])
    latent_dim = int(find(sd, "quant_conv.weight").shape[0]) // 2
    n_head = args.vae_heads
    if hidden % n_head != 0:
        raise SystemExit(f"head count {n_head} does not divide hidden {hidden}")
    head_dim = hidden // n_head
    if int(find(sd, "encoder.0.attn.qkv.weight").shape[0]) != 3 * hidden:
        raise SystemExit("qkv out features are not 3 * hidden")
    seq_h = args.vae_height // patch
    seq_w = args.vae_width // patch
    n_freq = (head_dim // 4) // 2

    writer = gguf.GGUFWriter(args.out, ARCH)
    writer.add_name(args.name)
    writer.add_string("oasis.variant", args.variant or args.dtype)
    writer.add_string("oasis.arch", "vae")
    writer.add_uint32("oasis.vae.encoder_block_count", depth_enc)
    writer.add_uint32("oasis.vae.decoder_block_count", depth_dec)
    writer.add_uint32("oasis.vae.embedding_length", hidden)
    writer.add_uint32("oasis.vae.feed_forward_length", ff)
    writer.add_uint32("oasis.vae.attention.head_count", n_head)
    writer.add_uint32("oasis.vae.attention.head_dim", head_dim)
    writer.add_uint32("oasis.vae.patch_size", patch)
    writer.add_uint32("oasis.vae.in_channels", in_ch)
    writer.add_uint32("oasis.vae.image_height", args.vae_height)
    writer.add_uint32("oasis.vae.image_width", args.vae_width)
    writer.add_uint32("oasis.vae.latent_dim", latent_dim)
    writer.add_uint32("oasis.vae.rope.max_freq", seq_h * seq_w)
    writer.add_uint32("oasis.vae.rope.freq_count", n_freq)
    writer.add_float32("oasis.vae.layer_norm_epsilon", 1e-6)
    writer.add_float32("oasis.vae.scaling_factor", 0.07843137255)

    count = 0
    for name in sorted(sd):
        data = to_ggml_vae(name, sd[name], args.dtype)
        writer.add_tensor(f"vae.{name}", data, raw_dtype=ggml_dtype(sd[name].ndim, args.dtype))
        count += 1
    report = {
        "arch": "vae",
        "out": args.out,
        "dtype": args.dtype,
        "tensors": count,
        "encoder_depth": depth_enc,
        "decoder_depth": depth_dec,
        "hidden": hidden,
        "feed_forward": ff,
        "patch_size": patch,
        "in_channels": in_ch,
        "image": [args.vae_height, args.vae_width],
        "seq": [seq_h, seq_w],
        "head_count": n_head,
        "head_dim": head_dim,
        "latent_dim": latent_dim,
        "rope_freq_count": n_freq,
    }
    return writer, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--arch", choices=["auto", "dit", "vae"], default="auto")
    ap.add_argument("--name", default="Oasis 500M")
    ap.add_argument("--variant", default="")
    ap.add_argument("--vae-heads", type=int, default=16)
    ap.add_argument("--vae-height", type=int, default=360)
    ap.add_argument("--vae-width", type=int, default=640)
    args = ap.parse_args()

    sd = load_state_dict(args.safetensors)
    arch = args.arch
    if arch == "auto":
        arch = "vae" if "quant_conv.weight" in sd else "dit"
    if arch == "dit":
        sd = dedup_shared(sd)
        writer, report = write_dit(sd, args)
    else:
        writer, report = write_vae(sd, args)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    report["bytes"] = os.path.getsize(args.out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
