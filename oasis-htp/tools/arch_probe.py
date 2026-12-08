"""Dump Oasis architecture facts from the reference implementation.

Builds the modules without weights and reports parameter counts, config, module census
and the shape flow of one DiT forward and one VAE encode/decode.

Usage:
    python arch_probe.py --ref-dir /path/to/open_oasis_master
"""
import argparse
import json
import os
import sys
import time

import torch


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def summarize(name, m):
    groups = {}
    for k, v in m.named_parameters():
        top = k.split(".")[0]
        groups[top] = groups.get(top, 0) + v.numel()
    return {"name": name, "total": nparams(m),
            "by_top": dict(sorted(groups.items(), key=lambda kv: -kv[1]))}


def census(m):
    c = {}
    for _, mod in m.named_modules():
        t = type(mod).__name__
        if t in ("Identity", "ModuleList", "Sequential", "Dropout"):
            continue
        c[t] = c.get(t, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def derived(m):
    """Tensors that are not in state_dict() and must be recomputed by the port."""
    dumped = set(m.state_dict().keys())
    return sorted(n for n, _ in list(m.named_parameters()) + list(m.named_buffers())
                  if n not in dumped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=os.environ.get("OASIS_REF", ""),
                    help="directory that contains dit.py and vae.py")
    args = ap.parse_args()
    if not args.ref_dir:
        ap.error("--ref-dir or OASIS_REF is required")
    sys.path.insert(0, args.ref_dir)

    from dit import DiT_models
    from vae import VAE_models

    torch.manual_seed(0)
    out = {"torch": torch.__version__}
    dit = DiT_models["DiT-S/2"]().eval()
    vae = VAE_models["vit-l-20-shallow-encoder"]().eval()
    out["dit"] = summarize("DiT-S/2", dit)
    out["vae"] = summarize("vit-l-20-shallow-encoder", vae)

    pe = dit.x_embedder
    out["dit_config"] = {
        "in_channels": dit.in_channels,
        "patch_size": dit.patch_size,
        "grid": list(pe.grid_size),
        "tokens_per_frame": pe.num_patches,
        "hidden": 1024,
        "depth": len(dit.blocks),
        "heads": dit.num_heads,
        "head_dim": 1024 // dit.num_heads,
        "mlp": int(1024 * 4.0),
        "max_frames": dit.max_frames,
        "external_cond_dim": dit.external_cond.in_features,
        "freq_embed": dit.t_embedder.frequency_embedding_size,
        "spatial_rotary_freqs": dit.spatial_rotary_emb.freqs.tolist(),
        "temporal_rotary_freqs_head8": dit.temporal_rotary_emb.freqs[:8].tolist(),
        "spatial_axial_table_shape": list(
            dit.spatial_rotary_emb.get_axial_freqs(*pe.grid_size).shape),
    }
    out["vae_config"] = {
        "input_hw": [vae.input_height, vae.input_width],
        "patch_size": vae.patch_size,
        "seq": [vae.seq_h, vae.seq_w],
        "seq_len": vae.seq_len,
        "patch_dim": vae.patch_dim,
        "latent_dim": vae.latent_dim,
        "enc_dim": vae.enc_dim,
        "enc_depth": len(vae.encoder),
        "dec_dim": vae.dec_dim,
        "dec_depth": len(vae.decoder),
        "heads": vae.decoder[0].attn.num_heads,
        "quant_conv_out": vae.quant_conv.out_features,
    }
    out["dit_modules"] = census(dit)
    out["vae_modules"] = census(vae)
    out["derived_state"] = {"dit": derived(dit), "vae": derived(vae)}

    B, T = 1, 3
    x = torch.randn(B, T, 16, 18, 32)
    t = torch.full((B, T), 500.0)
    act = torch.zeros(B, T, 25)
    act[..., 19] = 1.0
    t0 = time.perf_counter()
    with torch.no_grad():
        y = dit(x, t, act)
    out["dit_forward"] = {"out_shape": list(y.shape),
                          "sec_T3_fp32_cpu": round(time.perf_counter() - t0, 3)}

    img = torch.zeros(1, 3, 360, 640)
    t0 = time.perf_counter()
    with torch.no_grad():
        post = vae.encode(img * 2 - 1)
        z = post.mean * 0.07843137255
        rec = vae.decode(z / 0.07843137255)
    out["vae_forward"] = {"latent": list(z.shape), "recon": list(rec.shape),
                          "sec_fp32_cpu": round(time.perf_counter() - t0, 3)}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
