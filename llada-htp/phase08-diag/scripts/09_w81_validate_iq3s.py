#!/usr/bin/env python3
"""W8.1 C2: verify 225/225 HMX MUL_MAT coverage, one HTP split and no CPU fallback.

The log contains 103 scheduler dumps: 7 graph_reserve planning dumps (no
execute-op records) followed by 96 executed forward-graph dumps. The pass
criterion is applied to the 96 executed graphs, which must equal n_forward.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT / "evidence" / "w81-20261224-iq3s-type-census.json"
TS = re.compile(r"\d+\.\d{2}\.\d{3}\.\d{3} [DIWE] ")
NODE = re.compile(r"^node #\s*(\d+) \(\s*([^)]+?)\s*\):\s+(.*?)\s*\(\s*[^)]*?\)\s*\[([^\]]+)\]\s+use=([^,]+),c=(\d+):(.*)$")


def parse_groups(lines):
    groups = []
    cur = None
    for line in lines:
        if line.startswith("## SPLIT #"):
            idx = int(re.search(r"## SPLIT #(\d+)", line).group(1))
            if idx == 0:
                cur = {"split_lines": [], "nodes": [], "exec": []}
                groups.append(cur)
            if cur is not None:
                cur["split_lines"].append(line)
        elif cur is not None and re.match(r"^node #\s*\d+", line):
            cur["nodes"].append(line)
        elif cur is not None and "execute-op " in line:
            cur["exec"].append(line)
    return groups


def parse_mulmat(line, weights):
    parts = line.split("execute-op ", 1)[1].split("|")
    op = parts[0].split()[0]
    kernel = parts[-2].strip().split()[0]
    args = parts[1].split(" -> ")[0].strip().split(" x ")
    wnames = [w for w in args if w in weights]
    return op, kernel, wnames, parts[3].split(" -> ")[0].strip()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: 09_w81_validate_iq3s.py <tag-prefix> <evidence-output>")
    prefix = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    raw = prefix.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    txt = TS.sub("", raw)
    lines = txt.splitlines()
    groups = parse_groups(lines)
    executed = [g for g in groups if g["exec"]]
    plans = [g for g in groups if not g["exec"]]

    d = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    n_forward = int(d["n_forward"])
    ex_lines = [l for l in lines if "execute-op " in l]
    if n_forward == 0 or len(ex_lines) % n_forward != 0:
        raise SystemExit(f"execute-op count {len(ex_lines)} is not divisible by n_forward {n_forward}")
    chunk_size = len(ex_lines) // n_forward
    chunks = [tuple(l.split("execute-op ", 1)[1].split()[0] for l in ex_lines[i:i + chunk_size])
              for i in range(0, len(ex_lines), chunk_size)]

    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    weights = {x["name"] for x in census["tensors"] if x["is_matmul_weight"]}

    # Parse every executed graph: node backends, split count, and op sequence.
    node_backends = Counter()
    node_ops = Counter()
    seqs = set()
    unmatched_nodes = 0
    executed_split_hist = Counter()
    plan_split_hist = Counter()
    for g in groups:
        seq = []
        for line in g["nodes"]:
            m = NODE.match(line)
            if not m:
                unmatched_nodes += 1
                continue
            seq.append((int(m.group(1)), m.group(2).strip()))
            if g["exec"]:
                node_backends[m.group(4).strip()] += 1
                node_ops[m.group(2).strip()] += 1
        (executed_split_hist if g["exec"] else plan_split_hist)[len(g["split_lines"])] += 1
        if g["exec"]:
            seqs.add(tuple(seq))

    # Check every one of the 96 executed chunks, not only the first.
    first = ex_lines[:chunk_size]
    weight_counts_all = Counter()
    weight_counts_by_chunk = []
    kernel_checks_all = True
    non_hmx = 0
    for ci in range(n_forward):
        chunk = ex_lines[ci * chunk_size:(ci + 1) * chunk_size]
        cc = Counter()
        for line in chunk:
            if not line.startswith("ggml-hex: HTP0 execute-op"):
                kernel_checks_all = False
                continue
            op = line.split("execute-op ", 1)[1].split()[0]
            if not op.startswith("MUL_MAT"):
                continue
            o, kernel, wnames, _ = parse_mulmat(line, weights)
            if not kernel.startswith("hmx"):
                non_hmx += 1
            for w in wnames:
                cc[w] += 1
        weight_counts_by_chunk.append(cc)
        weight_counts_all.update(cc)
    all_chunks_weight_ok = all(c == Counter({w: 1 for w in weights}) for c in weight_counts_by_chunk)

    weight_groups = defaultdict(set)
    per_op_kernels = defaultdict(Counter)
    type_combos = defaultdict(Counter)
    for l in first:
        part = l.split("execute-op ", 1)[1].split("|")
        op = part[0].split()[0]
        if not op.startswith("MUL_MAT"):
            continue
        o, kernel, wnames, ty = parse_mulmat(l, weights)
        per_op_kernels[op][kernel] += 1
        type_combos[op][ty] += 1
        weight_groups[op].update(wnames)

    plan_cpu_groups = []
    for i, g in enumerate(groups):
        if g["exec"]:
            continue
        cpu = 0
        for line in g["nodes"]:
            m = NODE.match(line)
            if m and m.group(4).strip() == "CPU":
                cpu += 1
        if cpu:
            plan_cpu_groups.append({"group_index": i, "nodes": len(g["nodes"]), "splits": len(g["split_lines"]),
                                    "cpu_nodes": cpu})

    # graph_reserve lines document what the 7 zero-exec groups are.
    reserve_lines = [l for l in lines if "graph_reserve: reserving" in l]
    reserve_n_tokens = []
    for l in reserve_lines:
        m = re.search(r"n_tokens\s*=\s*(\d+)", l)
        if m:
            reserve_n_tokens.append(int(m.group(1)))

    okay = {
        "executed_graph_count_equals_n_forward": len(executed) == n_forward,
        "all_executed_graphs_have_exactly_one_split": set(executed_split_hist) == {1},
        "all_executed_splits_are_HTP0": all(len(g["split_lines"]) == 1 and g["split_lines"][0].startswith("## SPLIT #0: HTP0") for g in executed),
        "all_executed_node_backends_HTP0": set(node_backends) == {"HTP0"},
        "all_executed_node_lines_parsed": unmatched_nodes == 0,
        "all_executed_node_op_sequences_same": len(seqs) == 1,
        "all_execute_records_start_HTP0": all(l.startswith("ggml-hex: HTP0 execute-op") for l in ex_lines),
        "all_execute_chunks_same": len(set(chunks)) == 1,
        "all_96_chunks_have_225_weights_once": all_chunks_weight_ok,
        "all_matmul_kernels_hmx": non_hmx == 0,
    }
    report = {
        "tag": prefix.name,
        "source_log": str(prefix.with_suffix(".log")),
        "n_forward": n_forward,
        "n_output_tokens": d["n_output_tokens"],
        "early_stopped": d["early_stopped"],
        "first_eos_position": d.get("first_eos_position"),
        "exec_op_records": len(ex_lines),
        "exec_ops_per_forward": chunk_size,
        "exec_op_counts_per_forward": dict(Counter(l.split("execute-op ", 1)[1].split()[0] for l in first)),
        "scheduler_dump_count": len(groups),
        "scheduler_dump_groups_executed": len(executed),
        "scheduler_dump_groups_not_executed": len(plans),
        "executed_graphs_split_count_histogram": dict(executed_split_hist),
        "non_executed_plan_split_count_histogram": dict(plan_split_hist),
        "executed_nodes_per_graph_histogram": dict(Counter(len(g["nodes"]) for g in executed)),
        "executed_node_backends": dict(node_backends),
        "executed_node_ops_per_graph": {k: v // len(executed) for k, v in node_ops.items()},
        "node_unmatched": unmatched_nodes,
        "matmul_weight_count": len(weights),
        "all_96_chunks_have_225_weights_once": all_chunks_weight_ok,
        "weight_use_counts_per_chunk_first": dict(Counter(weight_counts_by_chunk[0].values())),
        "weight_group_counts": {k: len(v) for k, v in sorted(weight_groups.items())},
        "per_op_kernel_counts_1fwd": {k: dict(v) for k, v in sorted(per_op_kernels.items())},
        "type_combinations_1fwd": {k: dict(v) for k, v in sorted(type_combos.items())},
        "all_matmul_kernels_hmx": non_hmx == 0,
        "non_hmx_count": non_hmx,
        "non_executed_graph_reserve_plan_count": len(plans),
        "graph_reserve_lines": reserve_lines,
        "graph_reserve_n_tokens_in_order": reserve_n_tokens,
        "non_executed_plans_with_CPU_fallback": plan_cpu_groups,
        "note": (
            "The first 7 scheduler dumps have zero execute-op records and correspond to the 7 "
            "graph_reserve planning calls. Five of them (n_tokens=1 plans) schedule ffn_down on CPU. "
            "They are not executed forwards. The 96 executed forward graphs all have one HTP0 split, "
            "zero CPU nodes, 225/225 HMX MUL_MAT weights, and match n_forward."
        ),
        "checks": okay,
        "all_checks_pass": all(okay.values()),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tag": prefix.name, "all_checks_pass": all(okay.values()),
                      "checks": okay, "executed_graphs": len(executed),
                      "non_executed_plans": len(plans),
                      "plans_with_CPU_fallback": len(plan_cpu_groups),
                      "executed_split_hist": dict(executed_split_hist),
                      "executed_backends": dict(node_backends),
                      "kernel_classes": report["per_op_kernel_counts_1fwd"],
                      "type_combos": report["type_combinations_1fwd"]}, indent=2))
    raise SystemExit(0 if all(okay.values()) else 2)


if __name__ == "__main__":
    main()
