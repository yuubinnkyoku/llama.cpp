#!/usr/bin/env python3
"""Per-token chunking of the HOSTTIMING stream (h1 run, ngl 65).

Chunks on the big graph (n_nodes > 1000): one chunk ends with each big graph's
sync. Prints the per-token totals and the average composition.
"""
import re
import sys
import collections

LINE = re.compile(r"HOSTTIMING (\w+)")
GRAPH = re.compile(r"HOSTTIMING graph n_nodes=(\d+) n_ops=(\d+) us=(-?\d+)")
RPC = re.compile(r"HOSTTIMING rpc seq=(\d+) n_ops=(\d+) n_tensors=(\d+) n_bufs=(\d+) us=(-?\d+)")
WAIT = re.compile(r"HOSTTIMING wait batches=(\d+) us=(-?\d+)")
SYNC = re.compile(r"HOSTTIMING sync us=(-?\d+)")

def main(path):
    tok = []
    cur = collections.Counter()
    for line in open(path, errors="replace"):
        if "HOSTTIMING" not in line:
            continue
        m = GRAPH.search(line)
        if m:
            cur["graph_us"] += int(m.group(3)); cur["graph_n"] += 1
            cur["n_ops"] += int(m.group(2))
            cur["big"] = int(m.group(1)) > 1000
            continue
        m = RPC.search(line)
        if m:
            cur["rpc_us"] += int(m.group(5)); cur["rpc_n"] += 1
            continue
        m = WAIT.search(line)
        if m:
            cur["wait_us"] += int(m.group(2)); cur["wait_n"] += 1
            if int(m.group(1)) > 0:
                cur["wait_batches"] += int(m.group(1))
            # a token ends after the sync that follows the big graph's wait
            if cur.get("big") and cur["sync_after_big"] == 0:
                cur["sync_after_big"] = 1
            continue
        m = SYNC.search(line)
        if m:
            cur["sync_us"] += int(m.group(1)); cur["sync_n"] += 1
            if cur.get("big") and cur["sync_after_big"] == 1:
                tok.append(cur); cur = collections.Counter(); cur["sync_after_big"] = 0
                cur["big"] = 0
    return tok

def main2(path):
    toks = main(path)
    print("tokens chunked:", len(toks))
    if not toks:
        return
    keys = ["graph_us", "graph_n", "n_ops", "rpc_us", "wait_us", "wait_n", "wait_batches", "sync_us", "sync_n"]
    tot = {k: sum(t[k] for t in toks) for k in keys}
    n = len(toks)
    print("per token averages:")
    for k in keys:
        print("  %-14s %12.1f" % (k, tot[k] / n))
    # also show the last 3 tokens
    for t in toks[-3:]:
        print(" token:", {k: t[k] for k in keys})

if __name__ == "__main__":
    main2(sys.argv[1] if len(sys.argv) > 1 else "bench.err")
