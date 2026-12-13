#!/usr/bin/env python3
"""Sum the W4 task A logs: split timing, HTP timeline, DSP batch profile and the CPU op tables."""
import collections
import re
import sys


def parse(path):
    cpu_splits = collections.Counter()
    cpu_nodes = collections.Counter()
    htp_splits = collections.Counter()
    htp_nodes = collections.Counter()
    split_lines = 0
    timeline = collections.Counter()
    timeline_lines = 0
    dsp = collections.Counter()
    dsp_lines = 0
    cpu_tables = []
    cur = None
    windows = []
    frames = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            m = re.match(r"ggml-sched-split id (\d+) backend (\S+) nodes (\d+) avg_us (\d+) calls (\d+)", line)
            if m:
                sid, backend, nodes, avg_us, calls = m.groups()
                split_lines += 1
                key = int(sid)
                if backend == "CPU":
                    cpu_splits[key] = int(avg_us)
                    cpu_nodes[key] = int(nodes)
                else:
                    htp_splits[key] = int(avg_us)
                    htp_nodes[key] = int(nodes)
                continue
            m = re.match(r"ggml-hex: \S+ timeline t_ms \d+ batches (\d+) ops (\d+) submit_us (\d+) wait_us (\d+)", line)
            if m:
                b, ops, sub, wait = (int(v) for v in m.groups())
                timeline["batches"] += b
                timeline["ops"] += ops
                timeline["submit_us"] += sub
                timeline["wait_us"] += wait
                timeline_lines += 1
                continue
            m = re.match(r"ggml-hex: \S+ profile-op OPBATCH\|.*?\|usec (\d+)", line)
            if m:
                dsp["usec"] += int(m.group(1))
                dsp["batches"] += 1
                dsp_lines += 1
                continue
            m = re.match(r"ggml-hex: \S+ profile-op (\w+)\|.*?\|usec (\d+)", line)
            if m:
                dsp["op_" + m.group(1)] += int(m.group(2))
                dsp["ops"] += 1
                continue
            m = re.match(r"ggml-cpu-op-timing graphs (\d+) threads (\d+) total_ms ([\d.]+)", line)
            if m:
                cur = {"total_ms": float(m.group(3)), "ops": {}}
                cpu_tables.append(cur)
                continue
            m = re.match(r"ggml-cpu-op-timing (\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)", line)
            if m and cur is not None:
                cur["ops"][m.group(1)] = (int(m.group(2)), float(m.group(3)))
                continue
            m = re.match(r"window f(\d+) T=(\d+)\s+(\d+) forwards\s+([\d.]+) ms total\s+([\d.]+) ms/forward", line)
            if m:
                windows.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                                float(m.group(4)), float(m.group(5))))
                continue
            m = re.match(r"forward T=(\d+)\s+([\d.]+) ms wall\s+([\d.]+) ms cpu", line)
            if m:
                frames.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return dict(cpu_splits=cpu_splits, htp_splits=htp_splits, cpu_nodes=cpu_nodes, htp_nodes=htp_nodes,
                split_lines=split_lines, timeline=timeline, timeline_lines=timeline_lines, dsp=dsp,
                dsp_lines=dsp_lines, cpu_tables=cpu_tables, windows=windows, frames=frames)


def report(tag, path):
    r = parse(path)
    # the forward line needs --op-profile, so the window line is the reliable count
    n_fwd = len(r["frames"]) if r["frames"] else (r["windows"][0][2] if r["windows"] else 1)
    print(f"== {tag} {path}")
    for f in r["frames"]:
        print(f"   forward T={f[0]} wall {f[1]:.1f} ms cpu {f[2]:.1f} ms")
    if r["windows"]:
        for w in r["windows"]:
            print(f"   window f{w[0]:02d} T={w[1]:02d} {w[2]} forwards {w[4]:.1f} ms/forward")
    print(f"   split lines {r['split_lines']} cpu ids {len(r['cpu_splits'])} htp ids {len(r['htp_splits'])}")
    cpu_total = sum(r["cpu_splits"].values())
    htp_total = sum(r["htp_splits"].values())
    print(f"   split total per forward: cpu {cpu_total / 1000.0:.1f} ms  htp {htp_total / 1000.0:.1f} ms  sum {(cpu_total + htp_total) / 1000.0:.1f} ms")
    if r["cpu_splits"]:
        vals = sorted(r["cpu_splits"].values())
        print(f"   cpu split avg_us: min {vals[0]} p50 {vals[len(vals) // 2]} max {vals[-1]}")
        print(f"   cpu split nodes: total {sum(r['cpu_nodes'].values())} min {min(r['cpu_nodes'].values())} max {max(r['cpu_nodes'].values())}")
    if r["htp_splits"]:
        vals = sorted(r["htp_splits"].values())
        print(f"   htp split avg_us: min {vals[0]} p50 {vals[len(vals) // 2]} max {vals[-1]}")
        print(f"   htp split nodes: total {sum(r['htp_nodes'].values())}")
    t = r["timeline"]
    if t:
        print(f"   timeline lines {r['timeline_lines']} batches {t['batches']} ops {t['ops']}")
        print(f"   timeline per forward: submit {t['submit_us'] / 1000.0 / n_fwd:.1f} ms  wait {t['wait_us'] / 1000.0 / n_fwd:.1f} ms")
    d = r["dsp"]
    if d:
        others = {k: v for k, v in d.items() if k.startswith("op_") and k != "ops"}
        print(f"   dsp batches {d['batches']} ops {d['ops']} kernel per forward {d['usec'] / 1000.0 / n_fwd:.1f} ms")
        if others:
            top = sorted(others.items(), key=lambda kv: -kv[1])[:6]
            print("   dsp ops ms/forward: " + "  ".join(f"{k[3:]} {v / 1000.0 / n_fwd:.1f}" for k, v in top))
    if r["cpu_tables"]:
        node_total = sum(t["total_ms"] for t in r["cpu_tables"])
        print(f"   cpu tables {len(r['cpu_tables'])} node time per forward {node_total / n_fwd:.1f} ms")
        if r["cpu_splits"]:
            seg = cpu_total / 1000.0 / n_fwd
            print(f"   cpu segment wall {seg:.1f} ms - node time {node_total / n_fwd:.1f} ms"
                  f" = {(seg - node_total / n_fwd):.1f} ms over {len(r['cpu_splits'])} segments"
                  f" = {(seg - node_total / n_fwd) * 1000.0 / max(1, len(r['cpu_splits'])):.0f} us per segment")
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p.rsplit("/", 1)[-1].replace(".log", ""), p)
