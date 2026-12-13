#!/usr/bin/env python3
"""Summarize the llama-oasis-quantize report files into the candidate table.

The tool prints one row per tensor and type. This script groups by tensor class and
computes the aggregate error weighted by the MAC count of one DiT step: the mlp and the
attention run the window (m = tokens), the conditioning matmuls run one token.

Shapes come from weight-dist.json, so the table does not depend on which tool build wrote
the rows, and a subsampled row count never leaks into the size column.

Usage:
    python sum-candidates.py ../artifacts/weight-dist.json ../artifacts/report-*.txt
"""
import collections
import csv
import json
import sys


def tensor_class(name):
    for key in ("x_embedder", "mlp.fc1", "mlp.fc2", "to_qkv", "to_out", "adaLN",
                "t_embedder", "external_cond"):
        if key in name:
            return key
    return "other"


COND = ("adaLN", "t_embedder", "external_cond")


def main(dist_path, paths, tokens=144):
    shapes = {n: e["stats"]["shape"] for n, e in json.load(open(dist_path))["tensors"].items()}
    rows = []
    for path in paths:
        with open(path) as fh:
            for row in csv.reader(fh):
                if len(row) != 10 or row[0] in ("tensor", "type"):
                    continue
                name, typ = row[0], row[1]
                key = name[4:] if name.startswith("dit.") else name
                if key not in shapes:
                    continue
                r, k = shapes[key]
                cls = tensor_class(name)
                mac = k * r * (1 if cls in COND else tokens)
                rows.append({
                    "name": name, "type": typ, "rel": float(row[4]),
                    "rms_rel": float(row[5]), "max_abs": float(row[6]),
                    "bytes": int(row[7]), "cls": cls, "mac": mac, "params": k * r,
                })
    if not rows:
        raise SystemExit("no rows")

    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)

    print(f"{'type':8s} {'MiB':>8s} {'bpw':>6s} {'mac_rel':>9s} {'worst_rel':>9s} {'worst_tensor':<34s} {'adaLN_rel':>9s}")
    for typ, lst in sorted(by_type.items()):
        mac = sum(r["mac"] for r in lst)
        err = sum(r["mac"] * r["rel"] for r in lst)
        worst = max(lst, key=lambda r: r["rel"])
        nbytes = sum(r["bytes"] for r in lst)
        nparams = sum(r["params"] for r in lst)
        adaln = [r["rel"] for r in lst if r["cls"] == "adaLN"]
        print(f"{typ:8s} {nbytes / 2**20:8.1f} {8.0 * nbytes / nparams:6.3f} {err / mac:9.2e} "
              f"{worst['rel']:9.2e} {worst['name'][:34]:<34s} "
              f"{(sum(adaln) / len(adaln) if adaln else 0):9.2e}")

    print()
    print("per class:")
    for typ in ("iq4_xs", "q4_K", "q6_K", "iq2_s"):
        if typ not in by_type:
            continue
        classes = collections.defaultdict(list)
        for r in by_type[typ]:
            classes[r["cls"]].append(r)
        line = [f"{typ:8s}"]
        for cls in ("mlp.fc1", "mlp.fc2", "to_qkv", "to_out", "adaLN", "x_embedder"):
            if cls in classes:
                mean = sum(r["rel"] for r in classes[cls]) / len(classes[cls])
                line.append(f"{cls}={mean:.3e}")
        print("  ".join(line))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
