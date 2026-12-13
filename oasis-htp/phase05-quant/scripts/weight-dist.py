#!/usr/bin/env python3
"""Distribution and candidate-format error of the real Oasis DiT weights.

Every metric is measured on the released checkpoint, never on random weights:
the W1 parity run showed that random tensors do not represent the trained
distribution.

For each 2-D tensor the script takes a deterministic row subsample and runs the
gguf-py quantizer for every candidate type. The output is the per-tensor error
table that the format choice is based on. The exact error of the converted file
is measured separately from the GGUF itself.

Usage:
    python weight-dist.py --safetensors D:/models/oasis/oasis500m.safetensors \
        --out ../artifacts/weight-dist.json

Errors are reported three ways: rel is the Frobenius norm ratio, rms_rel is
sqrt(mean((w-q)^2)) / rms(w), max_abs is the largest single element error. The
first two are scale free, the third is not.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "gguf-py"))
import gguf  # noqa: E402

from gguf.constants import GGML_QUANT_SIZES  # noqa: E402
from gguf.quants import quantize, dequantize  # noqa: E402

CANDIDATES = [
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
    "Q4_0", "Q4_1", "IQ4_NL", "IQ4_XS", "MXFP4",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S",
]

# Row subsample per tensor. 96 rows keeps a 4096-row tensor under 0.4 M values
# while staying wide enough to catch a channel outlier row.
MAX_ROWS = 96


def qtype(name):
    return gguf.GGMLQuantizationType[name]


def bytes_per_row(name, k):
    blk, size = GGML_QUANT_SIZES[qtype(name)]
    return (k // blk) * size


def row_sample(n_rows, rng):
    if n_rows <= MAX_ROWS:
        return np.arange(n_rows)
    idx = np.linspace(0, n_rows - 1, MAX_ROWS)
    return np.unique(np.round(idx).astype(np.int64))


def measure(name, w):
    """Quantize one [rows, k] chunk and return the error metrics."""
    q = quantize(w, qtype(name))
    d = dequantize(q, qtype(name))
    diff = w - d
    denom = np.sqrt(np.mean(w.astype(np.float64) ** 2))
    return {
        "rel": float(np.linalg.norm(diff) / np.linalg.norm(w)),
        "rms_rel": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)) / denom),
        "max_abs": float(np.max(np.abs(diff))),
    }


def tensor_stats(w):
    a = np.abs(w)
    row_max = a.max(axis=1)
    row_rms = np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=1))
    med = float(np.median(row_rms))
    mean = float(w.mean())
    std = float(w.std())
    kurt = float(np.mean(((w - mean) / std) ** 4))
    return {
        "shape": list(w.shape),
        "params": int(w.size),
        "mean": mean,
        "std": std,
        "absmax": float(a.max()),
        "kurtosis": kurt,
        "outlier_frac_6sigma": float(np.mean(a > 6.0 * std)),
        "row_rms_max_over_median": float(row_rms.max() / med),
        "row_rms_p99_over_median": float(np.percentile(row_rms, 99) / med),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=144, help="m for the MAC weight")
    args = ap.parse_args()

    from safetensors import safe_open

    tensors = {}
    with safe_open(args.safetensors, framework="np") as f:
        names = [k for k in f.keys() if len(f.get_slice(k).get_shape()) == 2]
        names.sort()
        for name in names:
            tensors[name] = f.get_tensor(name).astype(np.float32)

    out = {"source": os.path.basename(args.safetensors), "tensors": {}, "candidates": CANDIDATES}
    totals = {c: {"bytes": 0, "params": 0, "mac_err": 0.0, "mac": 0.0} for c in CANDIDATES}

    for name, w in tensors.items():
        rows, k = w.shape
        idx = row_sample(rows, None)
        chunk = np.ascontiguousarray(w[idx, :])
        entry = {"stats": tensor_stats(w), "quant": {}}
        entry["stats"]["k"] = int(k)
        # MACs of this weight in one DiT step: k * rows * tokens.
        mac = float(k) * float(rows) * float(args.tokens)
        entry["mac_per_step"] = mac
        for cand in CANDIDATES:
            blk, _ = GGML_QUANT_SIZES[qtype(cand)]
            if k % blk != 0:
                continue
            try:
                m = measure(cand, chunk)
            except Exception as exc:  # a type the python quantizer cannot build
                entry["quant"][cand] = {"error": str(exc)}
                continue
            m["bytes"] = int(bytes_per_row(cand, k) * rows)
            m["bpw"] = 8.0 * m["bytes"] / float(w.size)
            entry["quant"][cand] = m
            t = totals[cand]
            t["bytes"] += m["bytes"]
            t["params"] += int(w.size)
            t["mac_err"] += m["rel"] * mac
            t["mac"] += mac
        out["tensors"][name] = entry

    for cand, t in totals.items():
        if t["mac"] > 0:
            t["mac_weighted_rel"] = t["mac_err"] / t["mac"]
        t["bpw_effective"] = 8.0 * t["bytes"] / float(t["params"]) if t["params"] else 0.0
        t.pop("mac_err")

    # Worst tensor per candidate: the gate has to survive the worst case, not the mean.
    worst = {}
    for cand in CANDIDATES:
        worst[cand] = {}
        for key in ("rel", "rms_rel", "max_abs"):
            best = max(
                ((e["quant"][cand].get(key, -1.0), n) for n, e in out["tensors"].items()
                 if cand in e["quant"] and key in e["quant"][cand]),
                default=(-1.0, ""),
            )
            worst[cand][key] = {"value": best[0], "tensor": best[1]}
    out["totals"] = totals
    out["worst"] = worst
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)

    print(f"{'type':8s} {'bpw':>6s} {'MiB':>8s} {'mac_rel':>9s} {'worst_rel':>9s} {'worst_rms':>9s} {'worst_abs':>9s}")
    for cand in CANDIDATES:
        t = totals[cand]
        if t["params"] == 0:
            continue
        wv = worst[cand]
        print(f"{cand:8s} {t['bpw_effective']:6.3f} {t['bytes'] / 2**20:8.1f} "
              f"{t.get('mac_weighted_rel', 0):9.2e} {wv['rel']['value']:9.2e} "
              f"{wv['rms_rel']['value']:9.2e} {wv['max_abs']['value']:9.2e}")


if __name__ == "__main__":
    main()
