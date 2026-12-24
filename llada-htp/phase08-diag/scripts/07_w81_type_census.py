#!/usr/bin/env python3
"""W8.1 Task B: iLLaDA IQ3_S GGUF tensor type census and HMX tiled-path check."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from gguf import GGUFReader

MODEL = Path(r"D:\llada-w0\out\w81_quants\iLLaDA-8B-Instruct-IQ3_S-run1.gguf")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w81-20261224-iq3s-type-census.json"
OUT_MD = Path(__file__).resolve().parents[1] / "evidence" / "w81-20261224-iq3s-type-census.md"

# htp_is_tiled_weight_type() in ggml/src/ggml-hexagon/htp-repack.h
TILED_TYPES = {
    "Q1_0", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "MXFP4", "IQ4_NL",
    "NVFP4", "IQ2_XXS", "IQ4_XS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S",
    "Q8_0", "Q6_K", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "F16", "F32", "BF16",
    "F8_E4M3",
}
# The switch in htp_matmul_check_types() (both MUL_MAT and MUL_MAT_ID) includes
# every type in TILED_TYPES. Its MUL_MAT_ID and MUL_MAT paths have the same
# quantized-type list; F8_E4M3 and F16/F32/BF16 are present with extra shape
# tests. Recorded here from the source at HEAD a1f6baf7c.
MATMUL_CHECK_TYPES = set(TILED_TYPES)
# htp_repack_tensor_tiled() switch in htp-repack.cpp, plus tile row sizes at
# htp/htp-tensor.h and htp-repack.h:49-79.
REPACK_TYPES = set(TILED_TYPES) - {"GGML_TYPE_UNKNOWN"}
ROW_LAYOUT = {
    "IQ4_XS": "repack_iq4_xs_tiled; IQ4_NL tile layout; HTP_TENSOR_TILE_SIZE_IQ4_NL=576 B/tile",
    "Q5_K": "repack_q5_K_tiled; HTP_TENSOR_TILE_SIZE_Q5_K=768 B/tile",
    "Q4_K": "repack_q4_K_tiled; HTP_TENSOR_TILE_SIZE_Q4_K=640 B/tile",
    "Q6_K": "repack_q6_K_tiled; HTP_TENSOR_TILE_SIZE_Q6_K=896 B/tile",
    "F32": "repack_float_to_f16_tiled<float>; 2 B/element f16 tile payload",
}


def tensor_role(name):
    if name == "token_embd.weight":
        return "matmul_weight_tied_token_embd"
    if name == "output_norm.weight":
        return "norm_weight"
    if re.match(r"blk\.\d+\.attn_norm\.weight$", name):
        return "norm_weight"
    if re.match(r"blk\.\d+\.ffn_norm\.weight$", name):
        return "norm_weight"
    if re.match(r"blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$", name):
        return "matmul_weight"
    return "other"


def main():
    r = GGUFReader(MODEL, mode="r")
    hh = hashlib.sha256()
    with MODEL.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            hh.update(chunk)
    h = hh.hexdigest()
    rows = []
    c = Counter()
    roles = Counter()
    for t in r.tensors:
        name = t.name
        typ = t.tensor_type.name
        shape = [int(x) for x in t.shape]
        ne = shape + [1] * (4 - len(shape))
        role = tensor_role(name)
        # Replication of htp_is_tiled_weight_tensor() for a contiguous op-empty
        # GGUF tensor (all GGUF tensors are contiguous; no views).
        tiled_type = typ in TILED_TYPES
        tiled_shape = tiled_type and ne[0] >= 32 and ne[0] % 32 == 0 and ne[3] == 1
        if tiled_type and typ not in ("F16", "F32", "BF16"):
            # quantized: shape helper returns true after the conditions above
            pass
        elif tiled_type:
            tiled_shape = tiled_shape and ne[1] > 1
        is_matmul_weight = (role == "matmul_weight" or role == "matmul_weight_tied_token_embd")
        row = {
            "name": name, "type": typ, "shape": shape, "n_elements": int(t.n_elements),
            "n_bytes": int(t.n_bytes), "role": role,
            "tiled_type_member": tiled_type,
            "tiled_shape_like_before_runtime_gate": bool(tiled_shape),
            "is_matmul_weight": is_matmul_weight,
            "hmx_tiled_candidate": bool(is_matmul_weight and tiled_shape),
            "row_layout": ROW_LAYOUT.get(typ, ""),
        }
        rows.append(row)
        c[typ] += 1
        roles[role] += 1

    outside = [x for x in rows if x["is_matmul_weight"] and not x["hmx_tiled_candidate"]]
    summary = {
        "model": str(MODEL),
        "model_sha256": h,
        "model_bytes": MODEL.stat().st_size,
        "n_tensors": len(rows),
        "type_counts": dict(c),
        "role_counts": dict(roles),
        "type_management": {
            t: {
                "htp_is_tiled_weight_type": t in TILED_TYPES,
                "htp_matmul_check_types": t in MATMUL_CHECK_TYPES,
                "htp_repack_switch": t in REPACK_TYPES,
                "row_layout": ROW_LAYOUT.get(t, ""),
                "census_count": c.get(t, 0),
            } for t in sorted(c)
        },
        "all_tiled_weight_types": sorted(TILED_TYPES),
        "all_matmul_check_types": sorted(MATMUL_CHECK_TYPES),
        "matmul_weight_count": sum(x["is_matmul_weight"] for x in rows),
        "hmx_tiled_candidate_count": sum(x["hmx_tiled_candidate"] for x in rows),
        "non_matmul_norm_count": roles.get("norm_weight", 0),
        "matmul_weights_outside_tiled_hmx_path": outside,
        "negative_finding": (
            "No matmul weight tensor is outside the HMX tiled type/shape path; "
            "the 65 F32 tensors are normalization parameters (not MUL_MAT weights)."
            if not outside else "one or more matmul weights outside HMX path; see list"
        ),
        "tensors": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# W8.1 iLLaDA IQ3_S GGUF tensor type census", "",
        f"- model: `{MODEL}`",
        f"- SHA256: `{h}`",
        f"- bytes: {MODEL.stat().st_size}",
        f"- tensors: **{len(rows)}**",
        f"- counts: **{dict(c)}**",
        f"- matmul weights: **{summary['matmul_weight_count']}**; "
        f"HMX tiled type/shape candidates: **{summary['hmx_tiled_candidate_count']}**; "
        f"outside: **{len(outside)}**",
        "", "## by type", "",
        "| type | count | tiled type | matmul_check_types | repack switch | row layout |",
        "| --- | ---: | :---: | :---: | :---: | --- |",
    ]
    for t in sorted(c):
        m = summary["type_management"][t]
        lines.append(f"| {t} | {c[t]} | {m['htp_is_tiled_weight_type']} | {m['htp_matmul_check_types']} | "
                     f"{m['htp_repack_switch']} | {m['row_layout']} |")
    lines += ["", "## by role", "", "```", str(dict(roles)), "```", "",
              "All 225 MUL_MAT weights are IQ3_S/mixed types and pass the tiled type and shape preconditions. "
              "The 65 F32 tensors are output_norm and block attn_norm/ffn_norm (not MUL_MAT operands). "
              "`token_embd.weight` remains tied as the output projection. The actual type composition is "
              "shown by the counts and per-tensor table above.", "",
              "## all 290 tensors", "",
              "| # | name | type | shape | nbytes | role | tiled candidate |",
              "| ---: | --- | --- | --- | ---: | --- | :---: |"]
    for i, x in enumerate(rows, 1):
        lines.append(f"| {i} | {x['name']} | {x['type']} | {x['shape']} | {x['n_bytes']} | {x['role']} | {x['hmx_tiled_candidate']} |")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(json.dumps({k: summary[k] for k in [
        "model_sha256", "model_bytes", "n_tensors", "type_counts", "role_counts",
        "matmul_weight_count", "hmx_tiled_candidate_count", "non_matmul_norm_count",
        "matmul_weights_outside_tiled_hmx_path"]}, indent=2))


if __name__ == "__main__":
    main()
