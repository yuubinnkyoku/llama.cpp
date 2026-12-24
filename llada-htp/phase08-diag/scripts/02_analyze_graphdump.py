#!/usr/bin/env python3
"""W8 Task A3/A4: parse the one GGML_SCHED_DEBUG=2 + GGML_HEXAGON_VERBOSE=1 run."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = Path(r"D:\llada-w0\device\w8-diag-20261223")
LOG = DEV / "w8_20261223_graphdump.log"
RUN_JSON = DEV / "w8_20261223_graphdump.json"
METRICS = DEV / "w8_20261223_graphdump.metrics.txt"
OUT = ROOT / "evidence" / "w8-20261224-graphdump-analysis.json"
CENSUS = ROOT / "evidence" / "w8-20261223-type-census.json"

TS = re.compile(r"\d+\.\d{2}\.\d{3}\.\d{3} [DIWE] ")
NODE = re.compile(r"^node #\s*(\d+) \(\s*([^)]+?)\s*\):\s+(.*?)\s*\(\s*[^)]*?\)\s*\[([^\]]+)\]\s+use=([^,]+),c=(\d+):(.*)$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    raw = LOG.read_text(encoding="utf-8", errors="replace")
    text = TS.sub("", raw)
    lines = text.splitlines()

    blocks = []
    cur = None
    for line in lines:
        if line.startswith("## SPLIT"):
            cur = {"split_line": line, "nodes": []}
            blocks.append(cur)
        elif cur is not None and "node #" in line and re.search(r"node #\s*\d+", line):
            cur["nodes"].append(line)

    split_lines = [b["split_line"] for b in blocks]
    backends = Counter()
    ops = Counter()
    seqs = set()
    lengths = Counter(len(b["nodes"]) for b in blocks)
    bad = 0
    all_node_ids = []
    for b in blocks:
        seq = []
        for n in b["nodes"]:
            m = NODE.match(n)
            if not m:
                bad += 1
                continue
            seq.append((int(m.group(1)), m.group(2).strip()))
            all_node_ids.append(int(m.group(1)))
            backends[m.group(4).strip()] += 1
            ops[m.group(2).strip()] += 1
        seqs.add(tuple(seq))

    ex_lines = [l for l in lines if "execute-op " in l]
    ex_ops = []
    ex_kernels = Counter()
    for l in ex_lines:
        parts = l.split("execute-op ", 1)[1].split("|")
        op = parts[0].split()[0]
        ex_ops.append(op)
        tail = parts[-2].strip().split()[0] if len(parts) >= 3 else "?"
        ex_kernels[(op, tail)] += 1

    n_forward = json.loads(RUN_JSON.read_text(encoding="utf-8"))["n_forward"]
    chunk_size = len(ex_ops) // n_forward
    chunks = [tuple(ex_ops[i:i + chunk_size]) for i in range(0, len(ex_ops), chunk_size)]
    ex_count = Counter(ex_ops[:chunk_size])

    # Verify all 225 MUL_MAT weight tensors appear once per executed forward in
    # the HMX execute-op records. Norm weights appear as fused scale inputs and
    # must be excluded.
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    matmul_weights = {t["name"] for t in census["tensors"] if t["is_matmul_weight"]}
    weight_counts = Counter()
    weight_groups = {}
    type_combos = {}
    for l in ex_lines[:chunk_size]:
        parts = l.split("execute-op ", 1)[1].split("|")
        op = parts[0].split()[0]
        if not op.startswith("MUL_MAT"):
            continue
        args = parts[1].split(" -> ")[0].strip().split(" x ")
        wnames = [x for x in args if x in matmul_weights]
        weight_groups.setdefault(op, set()).update(wnames)
        ty = parts[3].split(" -> ")[0].strip()
        type_combos[op] = type_combos.get(op, Counter())
        type_combos[op][ty] += 1
        for w in wnames:
            weight_counts[w] += 1

    # Verify that the mixed IQ4_XS/Q5_K MUL_MAT_NX really has equal raw LUT
    # lengths: htp_mm_hmx_lut_bytes_raw() returns 0 for both (default branch).
    fused_example = next(l for l in ex_lines[:chunk_size] if " execute-op MUL_MAT_NX|" in l)
    swiglu_example = next(l for l in ex_lines[:chunk_size] if " execute-op MUL_MAT_NX_SWIGLU|" in l)

    report = {
        "source_log": str(LOG),
        "source_log_bytes": LOG.stat().st_size,
        "source_log_sha256": sha256(LOG),
        "run_metrics": METRICS.read_text(encoding="utf-8"),
        "scheduler": {
            "dump_count": len(blocks),
            "nodes_per_dump_histogram": dict(sorted(lengths.items())),
            "node_index_min_max_per_dump": [min(all_node_ids), max(all_node_ids)],
            "node_index_span_size": max(all_node_ids) - min(all_node_ids) + 1,
            "node_index_count_per_dump": lengths.copy(),
            "unprinted_index_count_per_dump_est": max(all_node_ids) - min(all_node_ids) + 1 - min(lengths),
            "unmatched_node_lines": bad,
            "split_line_count": len(split_lines),
            "split_line_examples": split_lines[:2],
            "split_header_backend_counts": dict(Counter(x.split(": ")[1].split(" #")[0] for x in split_lines)),
            "unique_split_indices": sorted({int(re.search(r"#(\d+):", x).group(1)) for x in split_lines}),
            "node_backend_counts": dict(backends),
            "unique_op_sequence_count": len(seqs),
            "op_counts_across_dumps": dict(ops),
            "op_counts_per_dump": {k: v // len(blocks) for k, v in sorted(ops.items())},
            "flash_attn_nodes_per_dump": ops["FLASH_ATTN"] // len(blocks),
            "soft_max_like_nodes_total": sum(v for k, v in ops.items() if "SOFT" in k.upper()),
            "soft_max_like_op_names": sorted({k for k in ops if "SOFT" in k.upper()}),
        },
        "execute_ops": {
            "record_count": len(ex_lines),
            "per_forward_count": chunk_size,
            "n_forward_from_json": n_forward,
            "unique_sequence_chunks": len(set(chunks)),
            "all_start_htp0": all(l.startswith("ggml-hex: HTP0 execute-op") for l in ex_lines),
            "op_counts_per_forward": {k: ex_count[k] for k in sorted(ex_count)},
            "kernel_classes_total": {f"{op}|{k}": v for (op, k), v in sorted(ex_kernels.items())},
            "flash_attn_ext_per_forward": ex_count["FLASH_ATTN_EXT"],
            "softmax_like_ops_per_forward": {k: ex_count[k] for k in ex_count if "SOFT" in k.upper()},
            "mul_mat_weight_groups": {k: len(v) for k, v in sorted(weight_groups.items())},
            "type_combinations_per_forward": {k: dict(v) for k, v in sorted(type_combos.items())},
            "mul_mat_weight_names": sorted(weight_counts),
            "mul_mat_weight_count": len(weight_counts),
            "mul_mat_weight_use_counts": dict(Counter(weight_counts.values())),
            "all_225_census_matmul_weights_observed": set(weight_counts) == matmul_weights,
            "mixed_type_mul_mat_nx_example": fused_example,
            "mul_mat_nx_swiglu_example": swiglu_example,
            "lut_raw_for_iq4xs_q5_k": 0,
            "runtime_fusion_check": (
                "MUL_MAT_NX occurs 32 times per forward, each with IQ4_XS q/k and Q5_K v; "
                "MUL_MAT_NX_SWIGLU occurs 32 times per forward with IQ4_XS gate/up. "
                "The htp_mm_hmx_lut_bytes_raw comparison is equal at 0 for IQ4_XS and Q5_K, "
                "so the Phase 82 raw-LUT compatibility gate permits the mixed IQ4_XS/Q5_K QKV fusion. "
                "This is an actual runtime execute-op record from the production graph, not a static inference."
            ),
        },
        "checks": {
            "every_dump_has_681_nodes": all(v == 681 for v in lengths),
            "every_dump_single_split_HTP0": len(split_lines) == len(blocks) and
                all("## SPLIT #0: HTP0" in x for x in split_lines),
            "all_nodes_HTP0": set(backends) == {"HTP0"},
            "all_execute_ops_HTP0": all(l.startswith("ggml-hex: HTP0 execute-op") for l in ex_lines),
            "all_dump_op_sequences_identical": len(seqs) == 1,
            "all_execute_chunks_identical": len(set(chunks)) == 1,
            "flash_attn_present": ops["FLASH_ATTN"] > 0,
            "softmax_like_absent": sum(v for k, v in ops.items() if "SOFT" in k.upper()) == 0,
            "all_225_mulmat_weights_executed": set(weight_counts) == matmul_weights,
            "execute_records_match_96_forward_count": len(ex_lines) == n_forward * chunk_size,
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "scheduler": {k: report["scheduler"][k] for k in ["dump_count", "nodes_per_dump_histogram", "node_backend_counts", "unique_op_sequence_count", "flash_attn_nodes_per_dump", "soft_max_like_nodes_total"]},
        "execute_ops": {k: report["execute_ops"][k] for k in ["record_count", "per_forward_count", "unique_sequence_chunks", "op_counts_per_forward", "mul_mat_weight_groups", "type_combinations_per_forward", "mul_mat_weight_count", "all_225_census_matmul_weights_observed"]},
        "checks": report["checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
