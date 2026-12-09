"""Compare Oasis frame dumps as pixels: max abs, rms, PSNR, SSIM.

Frames are raw float32 in (C, H, W) order, values in [0, 1] after the reference
(decode + 1) / 2 and clamp. SSIM follows Wang et al. with an 11x11 Gaussian window,
sigma 1.5, computed per channel and averaged.

Usage:
    python vae_pixels.py --ref D:/tmp/oasis-w0/refH --our D:/tmp/oasis-w1/frames
    python vae_pixels.py --ref <dir> --our <dir> --json <out.json>
"""
import argparse
import json
import os

import numpy as np

WINDOW = 11
SIGMA = 1.5
C1 = 0.01 ** 2
C2 = 0.03 ** 2


def read_frame(path, shape):
    a = np.fromfile(path, dtype=np.float32)
    if a.size != shape[0] * shape[1] * shape[2]:
        raise SystemExit(f"size mismatch for {path}: {a.size}")
    return a.reshape(shape).astype(np.float64)


def gauss_kernel(n, sigma):
    x = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def blur(a, k):
    # separable convolution over the last two axes, valid region only
    out = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), -1, a)
    out = np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), -2, out)
    return out


def ssim(ref, our):
    k = gauss_kernel(WINDOW, SIGMA)
    m_ref = blur(ref, k)
    m_our = blur(our, k)
    v_ref = blur(ref * ref, k) - m_ref * m_ref
    v_our = blur(our * our, k) - m_our * m_our
    cov = blur(ref * our, k) - m_ref * m_our
    num = (2.0 * m_ref * m_our + C1) * (2.0 * cov + C2)
    den = (m_ref * m_ref + m_our * m_our + C1) * (v_ref + v_our + C2)
    return float((num / den).mean())


def compare(ref, our):
    d = our - ref
    mse = float((d * d).mean())
    psnr = float(-10.0 * np.log10(mse)) if mse > 0.0 else 99.0
    return {
        "max_abs": float(np.abs(d).max()),
        "rms": float(np.sqrt(mse)),
        "psnr": psnr,
        "ssim": ssim(ref, our),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--our", required=True)
    ap.add_argument("--shape", default="3,360,640")
    ap.add_argument("--prefix", default="frame_")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    refs = {f for f in os.listdir(args.ref) if f.startswith(args.prefix) and f.endswith(".bin")}
    ours = {f for f in os.listdir(args.our) if f.startswith(args.prefix) and f.endswith(".bin")}
    names = sorted(refs & ours)
    if not names:
        raise SystemExit(f"no {args.prefix}*.bin in both dirs")
    if refs != ours:
        print(f"note: {len(refs - ours)} reference only, {len(ours - refs)} ours only, skipped")

    print(f"{'frame':<14} {'max_abs':>10} {'rms':>10} {'psnr':>9} {'ssim':>10}")
    rows = {}
    for name in names:
        ref = read_frame(os.path.join(args.ref, name), shape)
        our = read_frame(os.path.join(args.our, name), shape)
        r = compare(ref, our)
        rows[name] = r
        print(f"{name:<14} {r['max_abs']:10.3e} {r['rms']:10.3e} {r['psnr']:9.3f} {r['ssim']:10.7f}")

    worst_psnr = min(r["psnr"] for r in rows.values())
    worst_ssim = min(r["ssim"] for r in rows.values())
    print(f"\nworst psnr {worst_psnr:.3f} dB, worst ssim {worst_ssim:.7f}, frames {len(rows)}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"frames": rows, "worst_psnr": worst_psnr, "worst_ssim": worst_ssim}, fh, indent=2)


if __name__ == "__main__":
    main()
