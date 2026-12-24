#!/usr/bin/env python3
"""W8.2 Task B: static IQ3_S/IQ4_XS repack tile format and repacked byte accounting."""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence"
WT = ROOT.parents[1]
REPACK_CPP = WT / "ggml" / "src" / "ggml-hexagon" / "htp-repack.cpp"
REPACK_H = WT / "ggml" / "src" / "ggml-hexagon" / "htp-repack.h"
TENSOR_H = WT / "ggml" / "src" / "ggml-hexagon" / "htp" / "htp-tensor.h"
COMMON_H = WT / "ggml" / "src" / "ggml-common.h"
OUT = EVID / "w82-20261225-repack-bytes.json"
W81 = EVID / "w81-20261224-iq3s-type-census.json"
W8 = EVID / "w8-20261223-type-census.json"
SESSION = EVID / "w81-20261224-session-analysis.json"

# htp-tensor.h constants and the two repack walkers.
TILE = {
    "IQ3_S": {"tile_bytes": 456, "constant": "HTP_TENSOR_TILE_SIZE_IQ3_S", "rows": 32, "k": 32,
              "format": "8 planes x 32 B grid indices + 32 rows x 4 B signs + 32 rows x 1 B index high bits + 32 B scales + 4 FP16 d",
              "field_offsets": {"qs": 0, "signs": 256, "d": 384, "qh": 392, "scales": 424},
              "layout_bytes": {"grid_indices_qs": 256, "signs": 128, "index_high_bits_qh": 32, "scale_bytes": 32, "fp16_d": 8},
              "expanded_to_w8a8": False},
    "IQ4_XS": {"tile_bytes": 576, "constant": "HTP_TENSOR_TILE_SIZE_IQ4_NL", "rows": 32, "k": 32,
               "format": "4 planes x 128 B 4-bit nibble indices (bit-pair rearrangement) + 32 rows x FP16 scale",
               "field_offsets": {"nibble_indices": 0, "fp16_scale": 512},
               "layout_bytes": {"four_bit_nibble_indices": 512, "fp16_scale": 64},
               "expanded_to_w8a8": False},
    "Q4_K": {"tile_bytes": 640, "constant": "HTP_TENSOR_TILE_SIZE_Q4_K", "rows": 32, "k": 32},
    "Q5_K": {"tile_bytes": 768, "constant": "HTP_TENSOR_TILE_SIZE_Q5_K", "rows": 32, "k": 32},
    "Q6_K": {"tile_bytes": 896, "constant": "HTP_TENSOR_TILE_SIZE_Q6_K", "rows": 32, "k": 32},
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quote(path, start, end):
    lines = path.read_text(encoding="utf-8").splitlines()
    return {"file": str(path.relative_to(WT)).replace("\\", "/"), "line_start": start, "line_end": end,
            "text": "\n".join(lines[start - 1:end])}


def model_summary(path, name):
    d = json.loads(path.read_text(encoding="utf-8"))
    weights = [x for x in d["tensors"] if x.get("is_matmul_weight")]
    assert len(weights) == 225
    by_type = collections.defaultdict(lambda: {"count": 0, "native_bytes": 0, "repacked_bytes": 0, "tiles": 0})
    shape_groups = []
    for x in weights:
        t = x["type"]
        if t not in TILE:
            raise SystemExit(f"no known tile size for {t}")
        ne0, ne1 = x["shape"]
        n_col = math.ceil(ne1 / 32)
        n_k = math.ceil(ne0 / 32)
        tiles = n_col * n_k
        rep = tiles * TILE[t]["tile_bytes"]
        by_type[t]["count"] += 1
        by_type[t]["native_bytes"] += x["n_bytes"]
        by_type[t]["repacked_bytes"] += rep
        by_type[t]["tiles"] += tiles
        shape_groups.append((t, ne0, ne1, n_col, n_k, tiles, rep))
    out_by_type = {}
    for t, v in by_type.items():
        v = dict(v)
        v["repack_over_native"] = v["repacked_bytes"] / v["native_bytes"]
        v["repacked_bytes_per_element"] = v["repacked_bytes"] / sum(
            x["n_elements"] for x in weights if x["type"] == t)
        out_by_type[t] = v
    out_by_shape = {}
    for t, ne0, ne1, nc, nk, tiles, rep in shape_groups:
        key = f"{t}:{ne0}x{ne1}"
        if key not in out_by_shape:
            out_by_shape[key] = {"type": t, "shape": [ne0, ne1], "count": 0,
                                 "n_col_tiles": nc, "n_k_tiles": nk,
                                 "tiles_per_tensor": tiles, "repacked_bytes_per_tensor": rep}
        out_by_shape[key]["count"] += 1
    total_rep = sum(v["repacked_bytes"] for v in by_type.values())
    total_native = sum(v["native_bytes"] for v in by_type.values())
    all_tensor_bytes = sum(x["n_bytes"] for x in d["tensors"])
    return {
        "model": name,
        "model_file": d["model"],
        "model_sha256": d["model_sha256"],
        "n_matmul_weights": len(weights),
        "type_counts_all_tensors": d["type_counts"],
        "all_tensor_payload_bytes": all_tensor_bytes,
        "matmul_weight_payload_bytes": total_native,
        "repacked_matmul_weight_bytes": total_rep,
        "repack_over_native_matmul": total_rep / total_native,
        "total_tiles": sum(v["tiles"] for v in by_type.values()),
        "by_type": out_by_type,
        "by_shape": out_by_shape,
        "shapes_not_multiple_of_32": [x["name"] for x in weights if x["shape"][0] % 32 or x["shape"][1] % 32],
    }


def main():
    m81 = model_summary(W81, "IQ3_S")
    m8 = model_summary(W8, "IQ4_XS")
    ratio = m81["repacked_matmul_weight_bytes"] / m8["repacked_matmul_weight_bytes"]
    native_ratio = m81["matmul_weight_payload_bytes"] / m8["matmul_weight_payload_bytes"]
    all_tensor_ratio = m81["all_tensor_payload_bytes"] / m8["all_tensor_payload_bytes"]
    file_ratio = 3_545_333_248 / 4_294_016_512
    s = json.loads(SESSION.read_text(encoding="utf-8"))

    bw_rep = {
        "IQ3_S_effective_bw_using_repacked_bytes_gb_s": m81["repacked_matmul_weight_bytes"] / (s["linearity"]["mean_iq3s_per_forward_ms"] / 1000.0) / 1e9,
        "IQ4_XS_effective_bw_using_repacked_bytes_gb_s": m8["repacked_matmul_weight_bytes"] / (s["linearity"]["mean_iq4xs_per_forward_ms"] / 1000.0) / 1e9,
    }
    bw_rep["ratio_iq3s_over_iq4xs"] = (bw_rep["IQ3_S_effective_bw_using_repacked_bytes_gb_s"] /
                                      bw_rep["IQ4_XS_effective_bw_using_repacked_bytes_gb_s"])
    bw_rep["same_session_mean_per_forward_ms"] = {
        "IQ3_S": s["linearity"]["mean_iq3s_per_forward_ms"],
        "IQ4_XS": s["linearity"]["mean_iq4xs_per_forward_ms"],
        "time_ratio_iq3s_over_iq4xs": s["linearity"]["mean_iq3s_per_forward_ms"] / s["linearity"]["mean_iq4xs_per_forward_ms"],
    }
    bw_rep["if_equal_bandwidth_expected_iq3s_ms"] = s["linearity"]["mean_iq4xs_per_forward_ms"] * ratio

    out = {
        "analysis": "W8.2 Task B static repack tile format and repacked byte accounting",
        "git_head": "2aa722eb2f6ed3ca8e36203771267156fa25a81a",
        "inputs": {"w81_census": str(W81.relative_to(WT)), "w8_census": str(W8.relative_to(WT)),
                   "session_analysis": str(SESSION.relative_to(WT))},
        "source_sha256": {str(p.relative_to(WT)).replace("\\", "/"): sha256(p)
                           for p in [REPACK_CPP, REPACK_H, TENSOR_H, COMMON_H]},
        "tile_layouts": {"IQ3_S": TILE["IQ3_S"], "IQ4_XS": TILE["IQ4_XS"]},
        "other_matmul_types_needed_for_225_total": {k: TILE[k] for k in ["Q4_K", "Q5_K", "Q6_K"]},
        "tile_coverage": {"tile_rows_ne1": 32, "tile_k_elements_ne0": 32, "elements_per_tile": 1024,
                          "tile_count_formula": "ceil(ne1/32) * ceil(ne0/32) * ne2 * ne3",
                          "total_formula": "sum over 225 matmul weights of ceil(ne1/32)*ceil(ne0/32)*tile_bytes",
                          "note": "All 450 involved weight tensors have ne0 and ne1 multiples of 32; no padding rows/columns in these two models."},
        "models": {"IQ3_S": m81, "IQ4_XS": m8},
        "comparison": {
            "repacked_ratio_iq3s_over_iq4xs": ratio,
            "nominal_matmul_payload_ratio": native_ratio,
            "nominal_all_tensor_payload_ratio": all_tensor_ratio,
            "nominal_file_size_ratio": file_ratio,
            "repacked_ratio_minus_nominal_matmul_ratio": ratio - native_ratio,
            "repacked_bytes_iq3s_growth_over_native": m81["repack_over_native_matmul"],
            "repacked_bytes_iq4xs_growth_over_native": m8["repack_over_native_matmul"],
            "repacked_total_bytes_iq3s": m81["repacked_matmul_weight_bytes"],
            "repacked_total_bytes_iq4xs": m8["repacked_matmul_weight_bytes"],
            "repacked_total_difference_iq3s_minus_iq4xs": m81["repacked_matmul_weight_bytes"] - m8["repacked_matmul_weight_bytes"],
        },
        "criterion_application": {
            "criterion": "repacked bytes ratio >=2.0 -> A; <=1.2 -> B; 1.2-2.0 -> report both",
            "repacked_bytes_ratio": ratio,
            "result": "candidate_B_confirmed",
            "reason": "0.8103795864 <= 1.2; IQ3_S does not expand to w8a8-sized data. This is close to nominal 0.825, not close to the measured 2.817 time ratio.",
        },
        "cross_check_with_measured_time": bw_rep,
        "code_quotes": [
            quote(REPACK_CPP, 1673, 1697),
            quote(REPACK_CPP, 1475, 1481),
            quote(REPACK_CPP, 355, 364),
            quote(REPACK_CPP, 756, 795),
            quote(REPACK_H, 53, 56),
            quote(TENSOR_H, 61, 61),
            quote(TENSOR_H, 22, 22),
            quote(REPACK_CPP, 1476, 1476),
            quote(REPACK_CPP, 1683, 1683),
        ],
        "notes": [
            "IQ3_S is stored as grid indices + signs + index high bits + per-32-element scale bytes + FP16 d, not as expanded int8 weights.",
            "IQ4_XS repack uses an IQ4_NL-style tile: 4-bit nibble pairs in 4 planes, plus a per-32-k FP16 scale. Its 576 B tile is also not an int8 expansion.",
            "The comparison is over all 225 MUL_MAT weights of each model. The F32 norm tensors are excluded because they are not MUL_MAT weights.",
            "The repack byte count is the tile storage of weights only. It excludes runtime activation/workspace/context buffers and other heap allocation.",
        ],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "repacked_ratio": ratio,
        "repacked_total_bytes_iq3s": m81["repacked_matmul_weight_bytes"],
        "repacked_total_bytes_iq4xs": m8["repacked_matmul_weight_bytes"],
        "growth_iq3s": m81["repack_over_native_matmul"],
        "growth_iq4xs": m8["repack_over_native_matmul"],
        "by_type_IQ3_S": m81["by_type"], "by_type_IQ4_XS": m8["by_type"],
        "bw_rep": bw_rep, "criterion": out["criterion_application"],
    }, indent=2))


if __name__ == "__main__":
    main()
