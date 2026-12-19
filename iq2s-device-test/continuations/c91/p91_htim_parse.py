#!/usr/bin/env python3
"""Aggregate GGML_HEXAGON_HOST_TIMING=1 lines from a llama-bench stderr log.

Lines (all to stderr, prefix "ggml-hex: HOSTTIMING"):
  graph n_nodes=N n_ops=M us=U
  rpc seq=S n_ops=N n_tensors=T n_bufs=B us=U
  wait batches=B us=U
  sync us=U
  event_sync us=U
"""
import re
import sys
import collections

PATS = {
    "graph": re.compile(r"HOSTTIMING graph n_nodes=(\d+) n_ops=(\d+) us=(-?\d+)"),
    "rpc": re.compile(r"HOSTTIMING rpc seq=(\d+) n_ops=(\d+) n_tensors=(\d+) n_bufs=(\d+) us=(-?\d+)"),
    "wait": re.compile(r"HOSTTIMING wait batches=(\d+) us=(-?\d+)"),
    "sync": re.compile(r"HOSTTIMING sync us=(-?\d+)"),
    "event_sync": re.compile(r"HOSTTIMING event_sync us=(-?\d+)"),
}


def parse(path):
    total_us = collections.defaultdict(int)
    count = collections.Counter()
    rpc_ops = collections.Counter()
    graph_nodes = collections.Counter()
    graph_ops = collections.Counter()
    wait_batches = collections.Counter()
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "HOSTTIMING" not in line:
                continue
            for kind, pat in PATS.items():
                m = pat.search(line)
                if not m:
                    continue
                count[kind] += 1
                if kind == "graph":
                    graph_nodes[int(m.group(1))] += 1
                    graph_ops[int(m.group(2))] += 1
                    total_us[kind] += int(m.group(3))
                elif kind == "rpc":
                    rpc_ops[int(m.group(2))] += 1
                    total_us[kind] += int(m.group(5))
                elif kind == "wait":
                    wait_batches[int(m.group(1))] += 1
                    total_us[kind] += int(m.group(2))
                else:
                    total_us[kind] += int(m.group(1))
                break
    return total_us, count, rpc_ops, graph_nodes, graph_ops, wait_batches


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "bench.err"
    ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    total_us, count, rpc_ops, graph_nodes, graph_ops, wait_batches = parse(path)
    print("== counts ==")
    for k in ("graph", "rpc", "wait", "sync", "event_sync"):
        print("  %-10s count=%-8d sum_us=%-12d avg_us=%.1f" %
              (k, count[k], total_us[k], total_us[k] / count[k] if count[k] else 0))
    print("rpc n_ops histogram (top 12):", rpc_ops.most_common(12))
    print("graph n_nodes histogram (top 8):", graph_nodes.most_common(8))
    print("graph n_ops histogram (top 8):", graph_ops.most_common(8))
    print("wait batches histogram:", wait_batches.most_common(5))
    if ntok:
        print("== per token (%d tokens) ==" % ntok)
        for k in ("graph", "rpc", "wait", "sync", "event_sync"):
            print("  %-10s us/token=%.1f  count/token=%.2f" % (k, total_us[k] / ntok, count[k] / ntok))
        print("  graph + rpc + wait us/token = %.1f" % ((total_us["graph"] + total_us["rpc"] + total_us["wait"]) / ntok))
    print("TOTAL_us graph=%d rpc=%d wait=%d sync=%d event_sync=%d" %
          (total_us["graph"], total_us["rpc"], total_us["wait"], total_us["sync"], total_us["event_sync"]))


if __name__ == "__main__":
    main()
