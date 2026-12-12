"""Produce fixed-seed Oasis reference artifacts for numerical parity checks.

The rollout mirrors open_oasis_master/generate.py, with three differences:
  - noise comes from an explicit splitmix64 + Box-Muller stream that the C++ port can
    reproduce bit for bit (see docs/03-graph-design.md D4), not from torch.randn;
  - the run is parameterised (frames, steps, seed) and every hash is recorded;
  - intermediates can be captured for one chosen (frame, step).

Runs without the gated checkpoint via --random-weights, which also writes the random
weights out as safetensors so the port can load exactly the same values.

Usage:
    python reference_run.py --ref-dir <open_oasis_master> --out <dir> \
        --weights oasis500m.safetensors --vae-weights vit-l-20.safetensors \
        --frames 4

    python reference_run.py --ref-dir <open_oasis_master> --out <dir> \
        --random-weights --frames 2 --steps 2
"""
import argparse
import hashlib
import json
import math
import os
import sys
import zlib

import numpy as np
import torch

MASK64 = (1 << 64) - 1
MIX1 = 0x9E3779B97F4A7C15
MIX2 = 0xBF58476D1CE4E5B9
MIX3 = 0x94D049BB133111EB


def _mix64(z):
    """splitmix64 finaliser on a uint64 numpy array."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(MIX2) & np.uint64(MASK64)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(MIX3) & np.uint64(MASK64)
    return (z ^ (z >> np.uint64(31))) & np.uint64(MASK64)


def normal_stream(seed, n):
    """Deterministic N(0,1) stream: splitmix64 -> Box-Muller, float32."""
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    pairs = (n + 1) // 2
    ctr = np.arange(2 * pairs, dtype=np.uint64)
    z = _mix64(np.uint64(seed) + np.uint64(MIX1) * (ctr + np.uint64(1)))
    u = (z >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))
    u1 = np.maximum(u[0::2], 2.0 ** -53)
    u2 = u[1::2]
    r = np.sqrt(-2.0 * np.log(u1))
    th = 2.0 * math.pi * u2
    out = np.empty(2 * pairs, dtype=np.float32)
    out[0::2] = (r * np.cos(th)).astype(np.float32)
    out[1::2] = (r * np.sin(th)).astype(np.float32)
    return out[:n]


NOISE_ABS_MAX = 20.0
SCALING_FACTOR = 0.07843137255
CHUNK_SEED_STRIDE = 1000
CTX_SEED_STRIDE = 2000
LATENT_C, LATENT_H, LATENT_W = 16, 18, 32
LATENT_ELEMS = LATENT_C * LATENT_H * LATENT_W


def randomize_model(model, seed, tag):
    """Overwrite every dumped parameter with fan-in scaled normals from the splitmix stream.

    The vendor initializer zeroes adaLN modulation and the final layer, so a model built
    with its own init returns exactly zero and hides every op error. Parity needs nonzero
    weights everywhere.

    Only tensors that state_dict() carries are touched. Non-persistent buffers such as the
    VAE rotary_freqs are derived state and must be recomputed by the port, so randomizing
    them here would make the dump an incomplete description of the model.

    Returns (count, names of derived tensors that were skipped).
    """
    dumped = set(model.state_dict().keys())
    count = 0
    skipped = []
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if name not in dumped:
                skipped.append(name)
                continue
            if not p.is_floating_point():
                continue
            fan_in = int(np.prod(p.shape[1:], dtype=np.int64)) if p.dim() > 1 else 1
            key = zlib.crc32(f"{tag}.{name}".encode("utf-8"))
            vals = normal_stream(seed * 1000003 + key, p.numel()) / math.sqrt(max(fan_in, 1))
            p.copy_(torch.from_numpy(vals.reshape(p.shape)))
            count += 1
    print(f"{tag}: randomized {count} tensors, derived state {skipped}", flush=True)
    return count, skipped


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tensor_hash(t):
    return sha256_bytes(t.detach().float().contiguous().numpy().tobytes())


def tensor_stats(t):
    t = t.detach().float()
    return {"abs_max": float(t.abs().max()), "mean": float(t.mean()), "std": float(t.std())}


def log(msg):
    print(msg, flush=True)


def expand_shared_rotary(model, sd):
    """Copy the shared rotary frequencies to every name the model holds.

    The reference builds one rotary module and passes it to every block, so all of those
    names are one tensor, and the released checkpoint keeps only blocks.0. Strict load then
    reports the rest missing and leaves the freshly built tables in place. The port derives
    the same values itself, so expanding here keeps the two sides on equal footing.
    """
    out = dict(sd)
    src = {"s_attn": "blocks.0.s_attn.rotary_emb.freqs",
           "t_attn": "blocks.0.t_attn.rotary_emb.freqs"}
    for attn, key in src.items():
        if key not in out:
            raise SystemExit(f"checkpoint has no {key}")
    shared = {"spatial_rotary_emb.freqs": src["s_attn"],
              "temporal_rotary_emb.freqs": src["t_attn"]}
    for top, from_key in shared.items():
        if top not in out:
            out[top] = out[from_key]
    for key in model.state_dict():
        if not key.endswith(".rotary_emb.freqs") or key in out:
            continue
        for attn, from_key in src.items():
            if "." + attn + "." in key:
                out[key] = out[from_key]
                break
    return out


def build(seed, ref_dir, weights, vae_weights, allow_missing):
    sys.path.insert(0, ref_dir)
    from dit import DiT_models
    from vae import VAE_models

    torch.manual_seed(seed)
    dit = DiT_models["DiT-S/2"]().eval()
    vae = VAE_models["vit-l-20-shallow-encoder"]().eval()

    report = {}
    for name, model, path in (("dit", dit, weights), ("vae", vae, vae_weights)):
        if path is None:
            report[name] = {"source": "random-init", "missing": [], "unexpected": []}
            continue
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        if name == "dit":
            sd = expand_shared_rotary(model, sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing and not allow_missing:
            raise SystemExit(f"{name}: {len(missing)} missing keys, first: {missing[:3]}")
        report[name] = {"source": os.path.basename(path),
                        "missing": list(missing), "unexpected": list(unexpected)}
        log(f"{name}: loaded {path} missing={len(missing)} unexpected={len(unexpected)}")
    return dit, vae, report


def synth_actions(frames, seed):
    """Deterministic stand-in for VPT actions: 24 keys plus camera buckets."""
    acts = np.zeros((frames, 25), dtype=np.float32)
    base = normal_stream(seed + 77, frames * 25).reshape(frames, 25)
    acts[:, :] = (np.abs(base) > 1.0).astype(np.float32)
    acts[:, 15] = np.clip(np.round(base[:, 15]), -1, 1)  # cameraX
    acts[:, 16] = np.clip(np.round(base[:, 16]), -1, 1)  # cameraY
    return torch.from_numpy(acts).unsqueeze(0)


def synth_prompt(seed):
    """Deterministic 360x640 frame in [0, 1]: gradient plus low-frequency noise."""
    h, w = 360, 640
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    n = normal_stream(seed + 99, h * w).reshape(h, w)
    # cheap block low-pass so the image is not pure noise
    n = n.reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3))
    n = np.repeat(np.repeat(n, 8, axis=0), 8, axis=1)[:h, :w]
    img = 0.5 + 0.25 * (y - 0.5) + 0.25 * (x - 0.5) + 0.15 * n
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    rgb = np.stack([img, img * 0.8 + 0.1, img * 0.6 + 0.2], axis=0)
    return torch.from_numpy(rgb)[None]


class Capture:
    def __init__(self):
        self.on = False
        self.tensors = {}
        self.handles = []

    def watch(self, name, module):
        def hook(_m, _inp, out):
            if self.on:
                self.tensors[name] = out.detach()
        self.handles.append(module.register_forward_hook(hook))

    def clear(self):
        self.tensors = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=os.environ.get("OASIS_REF", ""))
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--vae-weights")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0,
                    help="0 or 100 = full schedule, K > 0 runs the first K steps")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--capture", default="0,0", help="frame,step for intermediates")
    ap.add_argument("--decode", choices=["none", "last", "all"], default="last")
    ap.add_argument("--dump-v-frame", type=int, default=0,
                    help="dump v tensors for this frame (-1 disables)")
    ap.add_argument("--dump-steps", action="store_true",
                    help="dump per-step v and x_pred and the noise streams")
    ap.add_argument("--actions", default="",
                    help="vendor .actions.pt from open_oasis_master/sample_data;"
                         " default is a synthetic sequence")
    ap.add_argument("--prompt-bin", default="",
                    help="raw float32 3x360x640 frame in [0,1]; default is synthetic")
    ap.add_argument("--random-weights", action="store_true")
    ap.add_argument("--weights-dir", default="",
                    help="where to write random weights (default: the artifact dir);"
                         " point this outside the repo, the files are fp32 and ~3.4 GiB")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    if not args.ref_dir:
        ap.error("--ref-dir or OASIS_REF is required")
    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} exists and is not empty; pick a new directory")
    os.makedirs(args.out, exist_ok=True)
    frames = max(2, min(32, args.frames))
    steps = 100 if args.steps in (0, 100) else max(1, min(100, args.steps))

    weights, vae_weights = args.weights, args.vae_weights
    if args.random_weights:
        weights = vae_weights = None
    dit, vae, load_report = build(args.seed, args.ref_dir, weights, vae_weights,
                                 args.allow_missing)
    if args.random_weights:
        _, dit_derived = randomize_model(dit, args.seed, "dit")
        _, vae_derived = randomize_model(vae, args.seed, "vae")
        derived = {"dit": dit_derived, "vae": vae_derived}
    else:
        derived = {}

    files = {}
    if args.random_weights:
        from safetensors.torch import save_file
        wdir = args.weights_dir or args.out
        os.makedirs(wdir, exist_ok=True)
        for tag, model in (("dit", dit), ("vae", vae)):
            path = os.path.join(wdir, f"random-{tag}.safetensors")
            save_file({k: t.detach().clone().contiguous() for k, t in model.state_dict().items()}, path)
            files[os.path.basename(path)] = sha256_bytes(open(path, "rb").read())
        weights = os.path.join(wdir, "random-dit.safetensors")
        vae_weights = os.path.join(wdir, "random-vae.safetensors")
        load_report = {"dit": {"source": "deterministic random, fan-in scaled, dumped"},
                       "vae": {"source": "deterministic random, fan-in scaled, dumped"}}

    capture_frame, capture_step = (int(v) for v in args.capture.split(","))
    cap = Capture()
    cap.watch("x_embedder", dit.x_embedder)
    cap.watch("t_embedder", dit.t_embedder)
    cap.watch("external_cond", dit.external_cond)
    cap.watch("block0", dit.blocks[0])
    cap.watch("block15", dit.blocks[-1])
    cap.watch("final_layer", dit.final_layer)

    if args.prompt_bin:
        prompt = torch.from_numpy(
            np.fromfile(args.prompt_bin, dtype=np.float32).reshape(3, 360, 640))
        prompt = prompt.unsqueeze(0)
        prompt_src = os.path.basename(args.prompt_bin)
    else:
        prompt = synth_prompt(args.seed)
        prompt_src = "synthetic gradient + low-pass noise, 360x640, [0,1]"

    if args.actions:
        from utils import one_hot_actions
        raw = torch.load(args.actions, map_location="cpu", weights_only=False)
        seq = one_hot_actions(raw[:frames])
        while seq.shape[0] < frames:
            seq = torch.cat([seq, seq[-1:]], dim=0)
        actions = seq.unsqueeze(0)
        actions_src = os.path.basename(args.actions)
    else:
        actions = synth_actions(frames, args.seed)
        actions_src = "synthetic: keys from |N(0,1)| > 1, camera in {-1,0,1}"

    files["prompt.bin"] = sha256_bytes(prompt.numpy().tobytes())
    prompt.numpy().tofile(os.path.join(args.out, "prompt.bin"))
    actions.numpy().tofile(os.path.join(args.out, "actions.bin"))
    files["actions.bin"] = sha256_bytes(actions.numpy().tobytes())

    betas = None
    sys.path.insert(0, args.ref_dir)
    from utils import sigmoid_beta_schedule
    betas = sigmoid_beta_schedule(1000)
    ac = torch.cumprod(1.0 - betas, 0).float()

    manifest = {
        "torch": torch.__version__,
        "frames": frames,
        "steps": steps,
        "seed": args.seed,
        "noise": {
            "generator": "splitmix64 + Box-Muller, float32",
            "chunk_seed": "seed + 1000 * (frame_index + 1)",
            "ctx_seed": "seed + 2000 * (frame_index + 1) + step_index",
            "clamp": NOISE_ABS_MAX,
        },
        "weights": load_report,
        "derived_state": derived,
        "prompt": prompt_src,
        "actions": actions_src,
        "step_x_pred_sha256": [],
        "step_v_sha256": [],
        "step_v_stats": [],
        "files": {},
    }

    with torch.no_grad():
        z = vae.encode(prompt * 2 - 1).mean * SCALING_FACTOR
        # encode returns (b, h*w, c) with c innermost; latents are channel first
        x = z.reshape(1, LATENT_H, LATENT_W, LATENT_C).permute(0, 3, 1, 2).unsqueeze(1)
        manifest["latent_f00_stats"] = tensor_stats(x)
        files["latent_f00.bin"] = sha256_bytes(x.numpy().tobytes())
        x.numpy().tofile(os.path.join(args.out, "latent_f00.bin"))

        for i in range(1, frames):
            chunk = normal_stream(args.seed + CHUNK_SEED_STRIDE * (i + 1), LATENT_ELEMS)
            chunk = np.clip(chunk, -NOISE_ABS_MAX, NOISE_ABS_MAX)
            chunk = torch.from_numpy(chunk).reshape(1, 1, LATENT_C, LATENT_H, LATENT_W)
            if args.dump_steps:
                fn = f"noise_chunk_f{i:02d}.bin"
                chunk.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
            x = torch.cat([x, chunk], dim=1)
            start = max(0, i + 1 - 32)
            for step in range(steps):
                noise_idx = 100 - step
                ctx_idx = min(noise_idx, 30)
                t_ctx_val = 10.0 * ctx_idx - 1.0
                t_val = 10.0 * noise_idx - 1.0
                t_next_val = 10.0 * (noise_idx - 1) - 1.0
                if t_next_val < 0.0:
                    t_next_val = t_val

                x_curr = x[:, start:].clone()
                n_ctx = x_curr.shape[1] - 1
                t_ctx = torch.full((1, n_ctx), t_ctx_val)
                t_target = torch.full((1, 1), t_val)
                t_next = torch.full((1, 1), t_next_val)
                t = torch.cat([t_ctx, t_target], dim=1)

                if n_ctx > 0:
                    cn = normal_stream(args.seed + CTX_SEED_STRIDE * (i + 1) + step,
                                       n_ctx * LATENT_ELEMS)
                    cn = np.clip(cn, -NOISE_ABS_MAX, NOISE_ABS_MAX)
                    cn = torch.from_numpy(cn).reshape(1, n_ctx, LATENT_C, LATENT_H, LATENT_W)
                    if args.dump_steps:
                        fn = f"noise_ctx_f{i:02d}_s{step:03d}.bin"
                        cn.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                        files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
                    a = ac[torch.clamp(t_ctx.long(), 0, 999)].reshape(1, n_ctx, 1, 1, 1)
                    x_curr[:, :-1] = a.sqrt() * x_curr[:, :-1] + (1 - a).sqrt() * cn

                capturing = (i == capture_frame and step == capture_step)
                cap.on = capturing
                if capturing:
                    cap.clear()
                v = dit(x_curr, t, actions[:, start:i + 1])
                cap.on = False
                if args.dump_steps:
                    fn = f"v_f{i:02d}_s{step:03d}.bin"
                    v.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                    files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
                if capturing:
                    shapes = {}
                    for cname, cten in cap.tensors.items():
                        fn = f"capture_f{i:02d}_s{step:03d}_{cname}.bin"
                        cten.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                        files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
                        shapes[cname] = list(cten.shape)
                    manifest["capture"] = {"frame": i, "step": step, "tensors": shapes}

                a_t = ac[torch.clamp(t.long(), 0, 999)].reshape(1, t.shape[1], 1, 1, 1)
                a_n = ac[torch.clamp(t_next.long(), 0, 999)].reshape(1, 1, 1, 1, 1)
                x_start = a_t.sqrt() * x_curr - (1 - a_t).sqrt() * v
                x_noise = ((1 / a_t).sqrt() * x_curr - x_start) / (1 / a_t - 1).sqrt()
                x_pred = a_n.sqrt() * x_start + x_noise * (1 - a_n).sqrt()
                x[:, -1:] = x_pred[:, -1:]
                if args.dump_steps:
                    fn = f"x_f{i:02d}_s{step:03d}.bin"
                    x_pred.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                    files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())

                manifest["step_x_pred_sha256"].append(
                    {"frame": i, "step": step, "sha256": tensor_hash(x[:, -1:])})
                manifest["step_v_stats"].append(
                    {"frame": i, "step": step, **tensor_stats(v)})
                if i == args.dump_v_frame:
                    manifest["step_v_sha256"].append({"step": step, "sha256": tensor_hash(v)})
                    fn = f"v_f{i:02d}_s{step:03d}.bin"
                    v.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                    files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
                log(f"frame {i} step {step} t {t_val:.0f} ctx {t_ctx_val:.0f}")

        for f in range(frames):
            if f < 1:
                continue
            fn = f"latent_f{f:02d}.bin"
            x[:, f].float().contiguous().numpy().tofile(os.path.join(args.out, fn))
            files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())

        if args.decode != "none":
            targets = range(frames) if args.decode == "all" else [frames - 1]
            for f in targets:
                lat = x[0, f].permute(1, 2, 0).reshape(1, 576, 16)
                rec = (vae.decode(lat / SCALING_FACTOR) + 1) / 2
                rec = rec.clamp(0, 1)
                fn = f"frame_f{f:02d}.bin"
                rec.float().contiguous().numpy().tofile(os.path.join(args.out, fn))
                files[fn] = sha256_bytes(open(os.path.join(args.out, fn), "rb").read())
                manifest.setdefault("frame_sha256", {})[f"f{f:02d}"] = files[fn]
                log(f"decoded frame {f}")

    manifest["files"] = files
    manifest["weights_files"] = {"dit": weights, "vae": vae_weights}
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    log(f"wrote {args.out}/manifest.json")


if __name__ == "__main__":
    main()
