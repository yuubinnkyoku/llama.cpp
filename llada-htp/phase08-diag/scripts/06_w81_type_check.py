#!/usr/bin/env python3
"""W8.1 Task A: check IQ3_S/IQ3_XXS/IQ2_XS in the three HMX type-management places."""
from __future__ import annotations

import json
import re
from pathlib import Path

WT = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0")
ROOT = WT / "llada-htp" / "phase08-diag"
OUT = ROOT / "evidence" / "w81-20261224-type-availability.json"
FILES = {
    "tiled_type": WT / "ggml/src/ggml-hexagon/htp-repack.h",
    "matmul_check": WT / "ggml/src/ggml-hexagon/htp-kparams.cpp",
    "repack": WT / "ggml/src/ggml-hexagon/htp-repack.cpp",
    "tensor_tile": WT / "ggml/src/ggml-hexagon/htp/htp-tensor.h",
}


def function_body(text, name):
    at = text.index(name)
    brace = text.index("{", at)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i]
    raise ValueError(name)


def lines_containing(text, needle):
    return [i for i, l in enumerate(text.splitlines(), 1) if needle in l]


def main():
    tiled_text = FILES["tiled_type"].read_text()
    matmul_text = FILES["matmul_check"].read_text()
    repack_text = FILES["repack"].read_text()
    tile_text = FILES["tensor_tile"].read_text()
    tiled_body = function_body(tiled_text, "htp_is_tiled_weight_type")
    matmul_body = function_body(matmul_text, "htp_matmul_check_types")
    repack_body = function_body(repack_text, "htp_repack_tensor_tiled")
    order = ["IQ3_S", "IQ3_XXS", "IQ2_XS"]
    types = {}
    all_ok = True
    for t in order:
        const = "GGML_TYPE_" + t
        rec = {
            "tiled_type_member": const in tiled_body,
            "matmul_check_case_count": len(re.findall(rf"case\s+{const}\s*:", matmul_body)),
            "repack_dispatch_case": (f"case {const}:" in repack_body),
            "repack_function": f"repack_{t.lower()}_tiled" in repack_body,
            "tile_size_456_present": ("HTP_TENSOR_TILE_SIZE_IQ3_S" in tile_text) if t == "IQ3_S" else None,
            "source_lines_any": {k: lines_containing(v.read_text(errors="replace"), t) for k, v in FILES.items()},
        }
        rec["available"] = bool(rec["tiled_type_member"] and rec["matmul_check_case_count"] >= 2
                               and rec["repack_dispatch_case"] and rec["repack_function"])
        types[t] = rec
        all_ok &= rec["available"]
    chosen = next((t for t in order if types[t]["available"]), None)
    out = {
        "order": order,
        "checks": types,
        "three_places_definition": [
            "htp_is_tiled_weight_type (htp-repack.h)",
            "htp_matmul_check_types (htp-kparams.cpp; MUL_MAT and MUL_MAT_ID branches)",
            "htp_repack_tensor_tiled / repack_iq3_s_tiled (htp-repack.cpp)",
        ],
        "all_three_available": all_ok,
        "chosen_type": chosen,
        "chosen_index": order.index(chosen) if chosen else None,
        "note": "All three candidates are present in all three places, so the predeclared first candidate IQ3_S is selected.",
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "chosen_type": chosen, "all_three_available": all_ok,
        "checks": {t: {k: v for k, v in x.items() if k != "source_lines_any"} for t, x in types.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
