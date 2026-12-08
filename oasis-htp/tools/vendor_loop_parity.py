"""Check that reference_run.py reproduces the vendor rollout loop.

generate.py is executed from its own source with a small, asserted set of text
replacements:

  - total_frames comes from the CLI, the step loop is truncated to --steps,
  - the prompt frame and the action tensor come from a reference_run.py artifact,
  - the encoded prompt latent and the final latent are captured for comparison.

torch.randn and torch.randn_like are served from the same splitmix64 stream that
reference_run.py uses, in the order the vendor loop consumes it. torch.autocast is
disabled so both sides run fp32. Nothing else in the loop is touched.

Equal latents for every frame means the harness reproduces generate.py, which is the
property the W0 reference artifacts rest on.

Usage:
    python vendor_loop_parity.py --ref-dir <open_oasis_master> \
        --harness-dir <reference_run output> --out <dir> --frames 3 --steps 3
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_run as rr  # noqa: E402

LATENT_SHAPE = (rr.LATENT_C, rr.LATENT_H, rr.LATENT_W)

REPLACEMENTS = [
    ("    total_frames = 32",
     "    total_frames = FRAMES", 1),
    ("        for noise_idx in reversed(range(1, ddim_noise_steps + 1)):",
     "        for noise_idx in list(reversed(range(1, ddim_noise_steps + 1)))[:STEPS]:", 1),
    ('''    video_id = "snippy-chartreuse-mastiff-f79998db196d-20220401-224517.chunk_001"
    mp4_path = f"{os.getcwd()}/open_oasis_master/sample_data/{video_id}.mp4"
    actions_path = f"{os.getcwd()}/open_oasis_master/sample_data/{video_id}.actions.pt"
    video = read_video(mp4_path, pts_unit="sec")[0].float() / 255
    actions = one_hot_actions(torch.load(actions_path,map_location=torch.device('cpu')))
    offset = 100
    video = video[offset:offset+total_frames].unsqueeze(0)
    actions = actions[offset:offset+total_frames].unsqueeze(0)''',
     '''    video = INJECT["video"]
    actions = INJECT["actions"]''', 1),
    ('''    x = rearrange(x, "b t c h w -> (b t) (h w) c")''',
     '''    DUMP["latent"] = x.clone()
    x = rearrange(x, "b t c h w -> (b t) (h w) c")''', 1),
    ('''    x = rearrange(x, "(b t) (h w) c -> b t c h w", t=n_prompt_frames, h=H//vae.patch_size, w=W//vae.patch_size)''',
     '''    DUMP["x0"] = x.clone()
    x = rearrange(x, "(b t) (h w) c -> b t c h w", t=n_prompt_frames, h=H//vae.patch_size, w=W//vae.patch_size)''', 1),
]


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_state(path):
    from safetensors.torch import load_file
    if path.endswith(".safetensors"):
        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def patch_source(path):
    src = open(path, "r", encoding="utf-8").read()
    applied = []
    for old, new, count in REPLACEMENTS:
        found = src.count(old)
        if found != count:
            raise SystemExit(f"replacement matched {found} times, expected {count}:\n{old}")
        src = src.replace(old, new)
        applied.append({"old": old.splitlines()[0].strip(), "new": new.splitlines()[0].strip()})
    return src, applied


def noise_queue(seed, frames, steps):
    """Same stream, same order as reference_run.py: one chunk per frame, one ctx per step."""
    q = []
    for i in range(1, frames):
        chunk = rr.normal_stream(seed + rr.CHUNK_SEED_STRIDE * (i + 1), int(np.prod(LATENT_SHAPE)))
        chunk = np.clip(chunk, -rr.NOISE_ABS_MAX, rr.NOISE_ABS_MAX)
        q.append(("chunk", chunk.reshape(1, 1, *LATENT_SHAPE)))
        start = max(0, i + 1 - 32)
        n_ctx = i + 1 - start - 1
        for step in range(steps):
            cn = rr.normal_stream(seed + rr.CTX_SEED_STRIDE * (i + 1) + step,
                                  n_ctx * int(np.prod(LATENT_SHAPE)))
            cn = np.clip(cn, -rr.NOISE_ABS_MAX, rr.NOISE_ABS_MAX)
            q.append(("ctx", cn.reshape(1, n_ctx, *LATENT_SHAPE)))
    return q


class NoiseServer:
    def __init__(self, queue):
        self.queue = list(queue)
        self.pos = 0
        self.calls = []

    def _next(self, kind, shape):
        if self.pos >= len(self.queue):
            raise SystemExit(f"noise queue exhausted at {self.pos}, call {kind} {tuple(shape)}")
        want_kind, arr = self.queue[self.pos]
        if want_kind != kind or tuple(arr.shape) != tuple(shape):
            raise SystemExit(
                f"noise call {self.pos} is {kind} {tuple(shape)}, queue has {want_kind} {tuple(arr.shape)}")
        self.calls.append({"index": self.pos, "kind": kind, "shape": list(shape)})
        self.pos += 1
        return torch.from_numpy(arr.copy())

    def randn(self, *size, **kw):
        shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
        return self._next("chunk", shape)

    def randn_like(self, t, **kw):
        return self._next("ctx", t.shape)


class NoAutocast:
    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--harness-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty")
    os.makedirs(args.out, exist_ok=True)

    hman = json.load(open(os.path.join(args.harness_dir, "manifest.json")))
    if hman["frames"] != args.frames or hman["steps"] != args.steps:
        raise SystemExit(f"harness manifest is frames={hman['frames']} steps={hman['steps']}, "
                         f"CLI says {args.frames}/{args.steps}")

    prompt = np.fromfile(os.path.join(args.harness_dir, "prompt.bin"), dtype=np.float32)
    prompt = torch.from_numpy(prompt.reshape(3, 360, 640)).permute(1, 2, 0).unsqueeze(0)
    actions = torch.from_numpy(np.fromfile(os.path.join(args.harness_dir, "actions.bin"),
                                           dtype=np.float32).reshape(1, args.frames, 25))

    weights = hman["weights_files"]
    dit_sd = load_state(weights["dit"])
    vae_sd = load_state(weights["vae"])

    src, applied = patch_source(os.path.join(args.ref_dir, "generate.py"))
    server = NoiseServer(noise_queue(args.seed, args.frames, args.steps))

    real_randn, real_randn_like, real_autocast = torch.randn, torch.randn_like, torch.autocast
    real_load = torch.load

    import torchvision.io as tio
    # torchvision 0.29 dropped video I/O, so generate.py cannot import read_video there.
    had_read = hasattr(tio, "read_video")
    had_write = hasattr(tio, "write_video")
    real_read = getattr(tio, "read_video", None)
    real_write = getattr(tio, "write_video", None)

    def fake_load(path, *a, **kw):
        name = os.path.basename(str(path))
        if name == "oasis500m.pt":
            return dit_sd
        if name == "vit-l-20.pt":
            return vae_sd
        return real_load(path, *a, **kw)

    torch.randn = server.randn
    torch.randn_like = server.randn_like
    torch.autocast = NoAutocast
    torch.load = fake_load
    tio.read_video = lambda *a, **kw: (torch.zeros(1, 2, 2, 3), None, None)
    tio.write_video = lambda *a, **kw: None

    ns = {"__name__": "vendor_generate", "__file__": os.path.join(args.ref_dir, "generate.py"),
          "FRAMES": args.frames, "STEPS": args.steps,
          "INJECT": {"video": prompt.unsqueeze(1).repeat(1, args.frames, 1, 1, 1),
                     "actions": actions},
          "DUMP": {}}
    sys.path.insert(0, args.ref_dir)
    try:
        exec(compile(src, ns["__file__"], "exec"), ns)
        ns["run_mod"]()
    finally:
        torch.randn, torch.randn_like, torch.autocast = real_randn, real_randn_like, real_autocast
        torch.load = real_load
        if had_read:
            tio.read_video = real_read
        else:
            del tio.read_video
        if had_write:
            tio.write_video = real_write
        else:
            del tio.write_video

    latent = ns["DUMP"]["latent"]
    prompt_ref = torch.from_numpy(np.fromfile(os.path.join(args.harness_dir, "latent_f00.bin"),
                                             dtype=np.float32).reshape(LATENT_SHAPE))
    # captured before the encode rearrange, so still (b, h*w, c)
    prompt_got = ns["DUMP"]["x0"][0].float().reshape(LATENT_SHAPE[1], LATENT_SHAPE[2],
                                                     LATENT_SHAPE[0]).permute(2, 0, 1)
    per_frame = []
    for f in range(args.frames):
        ref = torch.from_numpy(np.fromfile(os.path.join(args.harness_dir, f"latent_f{f:02d}.bin"),
                                           dtype=np.float32).reshape(LATENT_SHAPE))
        got = latent[0, f].float()
        diff = (got - ref).abs()
        per_frame.append({
            "frame": f,
            "equal": bool(torch.equal(got, ref)),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "vendor_sha256": rr.tensor_hash(got),
            "harness_sha256": rr.tensor_hash(ref),
        })

    report = {
        "purpose": "Prove reference_run.py reproduces the vendor generate.py rollout loop. "
                   "Same weights, same prompt, same actions, same noise stream. "
                   "autocast is disabled so both sides are fp32.",
        "ref_dir": os.path.abspath(args.ref_dir),
        "generate_py_sha256": sha256_file(os.path.join(args.ref_dir, "generate.py")),
        "harness_manifest_sha256": sha256_file(os.path.join(args.harness_dir, "manifest.json")),
        "frames": args.frames,
        "steps": args.steps,
        "seed": args.seed,
        "weights": weights,
        "replacements": applied,
        "noise_calls": len(server.calls),
        "noise_calls_all_consumed": server.pos == len(server.queue),
        "per_frame": per_frame,
        "prompt_latent": {
            "equal": bool(torch.equal(prompt_got, prompt_ref)),
            "max_abs_diff": float((prompt_got - prompt_ref).abs().max()),
        },
        "result": {
            "all_frames_bit_equal": all(p["equal"] for p in per_frame),
        },
        "not_done": [
            "real checkpoint (gated)",
            "fp16 autocast path of the vendor loop (disabled on purpose)",
        ],
    }
    with open(os.path.join(args.out, "vendor-loop-parity.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report["result"], indent=1))
    print(json.dumps(per_frame, indent=1))


if __name__ == "__main__":
    main()
