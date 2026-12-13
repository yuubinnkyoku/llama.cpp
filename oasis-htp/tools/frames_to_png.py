"""Write Oasis frame dumps as PNG for visual review.

Frames are raw float32 in (C, H, W) order with values in [0, 1]. The dump is already
clamped by the CLI, so the conversion only scales to 8 bits.

    python frames_to_png.py --dir /d/tmp/oasis-w5/frames-b1 --out /d/tmp/oasis-w5/png-b1
"""
import argparse
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="3,360,640")
    ap.add_argument("--prefix", default="frame_")
    args = ap.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    os.makedirs(args.out, exist_ok=True)
    names = sorted(f for f in os.listdir(args.dir) if f.startswith(args.prefix) and f.endswith(".bin"))
    if not names:
        raise SystemExit(f"no {args.prefix}*.bin in {args.dir}")
    for name in names:
        a = np.fromfile(os.path.join(args.dir, name), dtype=np.float32)
        if a.size != shape[0] * shape[1] * shape[2]:
            raise SystemExit(f"size mismatch for {name}: {a.size}")
        img = a.reshape(shape).transpose(1, 2, 0)
        rgb = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out = os.path.join(args.out, name.replace(".bin", ".png"))
        Image.fromarray(rgb, "RGB").save(out)
        print(f"{name} -> {out}")


if __name__ == "__main__":
    main()
