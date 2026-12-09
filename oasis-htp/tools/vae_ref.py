"""Dump VAE encode and decode reference tensors for the ggml port.

The reference model comes from a fixed source tree and loads strict from safetensors.
Forward hooks capture every stage. Each stage goes to a raw float32 file.
manifest.json holds the shape and the sha256 of each file, so the C++ side needs no
tensor library. The tool also decodes three rollout latents and compares the frame
hashes with the manifest of that rollout.

Usage:
    python oasis-htp/tools/vae_ref.py \
        --weights D:/tmp/oasis-w1/weights-ref/random-vae.safetensors \
        --prompt D:/tmp/oasis-w1/roll1/prompt.bin \
        --latents D:/tmp/oasis-w1/roll1 \
        --out D:/tmp/oasis-w1/vaeref
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import torch

# Reference source tree with vae.py and its imports.
REF_DIR = "/d/tmp/oasis-w0/ref"
# The reference pipeline divides latents by this value before decode.
SCALING_FACTOR = 0.07843137255
IMG_H, IMG_W = 360, 640
LATENT_C, LATENT_H, LATENT_W = 16, 18, 32
FRAME_IDS = (0, 1, 2)
ENC_BLOCKS = 6
DEC_BLOCKS = 12


def native_path(path):
    """Map an MSYS path such as /d/tmp to a Windows path such as D:/tmp."""
    m = re.match(r"^/([A-Za-z])/(.*)$", path)
    if os.name == "nt" and m is not None:
        return m.group(1).upper() + ":/" + m.group(2)
    return path


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(msg, flush=True)


def read_bin(path, shape):
    """Read a raw float32 file and reshape it."""
    arr = np.fromfile(path, dtype=np.float32)
    want = int(np.prod(shape))
    if arr.size != want:
        raise SystemExit(f"{path}: {arr.size} values, expected {want}")
    return torch.from_numpy(arr.reshape(shape))


def write_tensor(root, rel, tensor, index):
    """Write one tensor as contiguous float32 and record its shape and hash."""
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = tensor.detach().float().contiguous().numpy().astype(np.float32)
    arr.tofile(path)
    index[rel] = {"shape": [int(v) for v in arr.shape], "sha256": sha256_bytes(arr.tobytes())}
    return arr


def watch(captured, name, module):
    """Store the module output under a fixed name."""
    module.register_forward_hook(
        lambda _m, _i, out: captured.__setitem__(name, out.detach()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="VAE safetensors state_dict")
    ap.add_argument("--prompt", required=True, help="raw float32 3x360x640 image in [0,1]")
    ap.add_argument("--latents", required=True,
                    help="directory with latent_f00.bin .. latent_f02.bin and manifest.json")
    ap.add_argument("--out", required=True, help="output root for the reference dump")
    args = ap.parse_args()

    weights = native_path(args.weights)
    prompt_path = native_path(args.prompt)
    latents_dir = native_path(args.latents)
    out = native_path(args.out)
    os.makedirs(out, exist_ok=True)

    sys.path.insert(0, native_path(REF_DIR))
    import vae

    from safetensors.torch import load_file
    state = load_file(weights)
    model = vae.VAE_models["vit-l-20-shallow-encoder"]()
    model.load_state_dict(state, strict=True)
    model.eval()
    if len(model.encoder) != ENC_BLOCKS or len(model.decoder) != DEC_BLOCKS:
        raise SystemExit(f"block counts {len(model.encoder)} {len(model.decoder)}")
    log(f"weights: {weights} ({len(state)} tensors, strict load)")

    captured = {}
    watch(captured, "patch_embed", model.patch_embed)
    watch(captured, "enc_norm", model.enc_norm)
    watch(captured, "moments", model.quant_conv)
    watch(captured, "post_quant", model.post_quant_conv)
    watch(captured, "dec_norm", model.dec_norm)
    watch(captured, "predictor", model.predictor)
    for i, blk in enumerate(model.encoder):
        watch(captured, f"encoder.{i}", blk)
    for i, blk in enumerate(model.decoder):
        watch(captured, f"decoder.{i}", blk)

    index = {}

    # Encode: pixels in [0,1] become [-1,1], as in the reference pipeline.
    prompt = read_bin(prompt_path, (1, 3, IMG_H, IMG_W))
    x = prompt * 2 - 1
    write_tensor(out, "encode/in/x.bin", x, index)
    captured.clear()
    with torch.no_grad():
        post = model.encode(x)
    # The posterior mean is the first half of the quant_conv channels.
    moments = captured["moments"]
    mean = torch.chunk(moments, 2, dim=2)[0]
    if not torch.equal(mean, post.mean):
        raise SystemExit("posterior mean differs from the first half of moments")
    enc_names = ["patch_embed"] + [f"encoder.{i}" for i in range(ENC_BLOCKS)] + ["enc_norm", "moments"]
    for name in enc_names:
        write_tensor(out, f"encode/{name}.bin", captured[name], index)
    write_tensor(out, "encode/mean.bin", mean, index)
    log(f"encode: mean {index['encode/mean.bin']['shape']} sha256 {index['encode/mean.bin']['sha256']}")

    # Decode: the manifest latent is channel first, the decoder wants (b, h*w, c).
    captured.clear()
    lat0 = read_bin(os.path.join(latents_dir, "latent_f00.bin"),
                    (1, LATENT_C, LATENT_H, LATENT_W))
    z = lat0[0].permute(1, 2, 0).reshape(1, LATENT_H * LATENT_W, LATENT_C) / SCALING_FACTOR
    write_tensor(out, "decode/in/z.bin", z, index)
    with torch.no_grad():
        img = model.decode(z)
    dec_names = ["post_quant"] + [f"decoder.{i}" for i in range(DEC_BLOCKS)] + ["dec_norm", "predictor"]
    for name in dec_names:
        write_tensor(out, f"decode/{name}.bin", captured[name], index)
    write_tensor(out, "decode/img.bin", img, index)
    if list(img.shape) != [1, 3, IMG_H, IMG_W]:
        raise SystemExit(f"decode output shape {list(img.shape)}")
    log(f"decode: img {index['decode/img.bin']['shape']} sha256 {index['decode/img.bin']['sha256']}")

    # Rotary freqs are a non-persistent buffer, so the port must derive them.
    # All 18 blocks must hold the same bits.
    blocks = [f"encoder.{i}" for i in range(ENC_BLOCKS)] + [f"decoder.{i}" for i in range(DEC_BLOCKS)]
    modules = list(model.encoder) + list(model.decoder)
    first = model.encoder[0].attn.rotary_freqs
    write_tensor(out, "rotary.bin", first, index)
    mismatch = []
    for name, blk in zip(blocks, modules):
        buf = blk.attn.rotary_freqs
        if buf.dtype != first.dtype or tuple(buf.shape) != tuple(first.shape):
            mismatch.append(name)
        elif not torch.equal(buf, first):
            mismatch.append(name)
    log(f"rotary: {index['rotary.bin']['shape']} sha256 {index['rotary.bin']['sha256']} "
        f"identical blocks {len(blocks) - len(mismatch)}/{len(blocks)}")

    # Decode the three rollout latents and compare the frame hashes.
    ref_manifest_path = os.path.join(latents_dir, "manifest.json")
    ref = {}
    if os.path.exists(ref_manifest_path):
        with open(ref_manifest_path, "r", encoding="utf-8") as f:
            ref = json.load(f)
    else:
        log(f"warning: no manifest at {ref_manifest_path}")
    expected = ref.get("frame_sha256", {})
    ref_files = ref.get("files", {})
    if not expected:
        log("warning: manifest has no frame_sha256, so the frames cannot be compared")

    frames = {}
    for f in FRAME_IDS:
        lat_name = f"latent_f{f:02d}.bin"
        lat_path = os.path.join(latents_dir, lat_name)
        lat = read_bin(lat_path, (1, LATENT_C, LATENT_H, LATENT_W))
        with torch.no_grad():
            rec = (model.decode(
                lat[0].permute(1, 2, 0).reshape(1, LATENT_H * LATENT_W, LATENT_C)
                / SCALING_FACTOR) + 1) / 2
        rec = rec.clamp(0.0, 1.0)
        rel = f"frames/frame_f{f:02d}.bin"
        write_tensor(out, rel, rec, index)
        actual = index[rel]["sha256"]
        want = expected.get(f"f{f:02d}", "")
        status = "match" if want == actual and want else ("mismatch" if want else "missing_reference")
        log(f"frame f{f:02d} {status}: expected {want or '-'} actual {actual}")
        lat_sha = sha256_file(lat_path)
        frames[f"f{f:02d}"] = {
            "latent": lat_name,
            "latent_sha256": lat_sha,
            "latent_in_manifest": "match" if ref_files.get(lat_name) == lat_sha else "mismatch",
            "expected": want,
            "actual": actual,
            "status": status,
        }

    manifest = {
        "kind": "vae-ref",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "ref_dir": native_path(REF_DIR).replace("\\", "/"),
        "scaling_factor": SCALING_FACTOR,
        "image": [3, IMG_H, IMG_W],
        "latent": [LATENT_C, LATENT_H, LATENT_W],
        "weights": {
            "path": weights.replace("\\", "/"),
            "sha256": sha256_file(weights),
            "tensors": len(state),
        },
        "files": index,
        "frames": {
            "reference_manifest": ref_manifest_path.replace("\\", "/"),
            "result": frames,
        },
        "derived_state": {
            "rotary_freqs": {
                "source": "vae.encoder[0].attn.rotary_freqs",
                "shape": index["rotary.bin"]["shape"],
                "sha256": index["rotary.bin"]["sha256"],
                "blocks": len(blocks),
                "identical": "yes" if not mismatch else "no",
                "mismatch": mismatch,
                "layout": "cat of the H axis freqs and the W axis freqs, each doubled in the last dim",
            },
        },
    }
    out_manifest = os.path.join(out, "manifest.json")
    with open(out_manifest, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    log(f"manifest: {out_manifest}")

    if mismatch:
        raise SystemExit(f"rotary buffers differ: {mismatch}")
    bad = [k for k, v in frames.items() if v["status"] == "mismatch"]
    if bad:
        raise SystemExit(f"frame hashes differ for {bad}; the decode recipe is wrong")
    if not expected:
        log("no frame comparison was possible; the dump itself is complete")
        return
    log("all frame hashes match the rollout")


if __name__ == "__main__":
    main()
