#!/usr/bin/env python3
"""Parse a GGML_HEXAGON_PROFILE=1 stderr log: per-op profile lines and OPBATCH lines."""
import re, sys, collections

OP_RE = re.compile(r"profile-op (.*)\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")
BATCH_RE = re.compile(r"profile-op OPBATCH\|----\|n-ops (\d+)\|(.*)\|----\|----\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)")

def parse(path):
    ops = []      # (opname, vars, usec, cycles, start)
    batches = []  # (n_ops, evt, usec, cycles, start)
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "profile-op OPBATCH" in line:
                m = BATCH_RE.search(line)
                if m:
                    batches.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))))
            elif "profile-op " in line:
                m = OP_RE.search(line)
                if m:
                    ops.append((m.group(1).split("|")[0], m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return ops, batches

def main(path):
    ops, batches = parse(path)
    tot = sum(o[2] for o in ops)
    btot = sum(b[2] for b in batches)
    print("ops", len(ops), "sum_us", tot, "batches", len(batches), "batch_sum_us", btot)
    print("op-line time / batch-line time = %.3f" % (tot / btot if btot else float("nan")))
    print("n-ops histogram (top 15):")
    for n, c in collections.Counter(b[0] for b in batches).most_common(15):
        print("  n-ops %5d : %4d  (usec %d)" % (n, c, sum(b[2] for b in batches if b[0] == n)))
    print("op types (by type string):")
    by = collections.defaultdict(lambda: [0, 0])
    for o in ops:
        parts = o[1].split("|")
        t = parts[6] if len(parts) > 6 else "?"
        by[t][0] += 1
        by[t][1] += o[2]
    for t, (c, us) in sorted(by.items(), key=lambda kv: -kv[1][1])[:15]:
        print("  %-40s n=%5d usec=%10d" % (t[:40], c, us))
    print("top op names:")
    for name, c in collections.Counter(o[0] for o in ops).most_common(12):
        print("  %-28s %4d" % (name, c))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cli.err")
