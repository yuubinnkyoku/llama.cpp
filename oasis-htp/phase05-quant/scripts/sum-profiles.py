"""Summarize the W5 device logs.

The production A/B logs carry the CLI window lines, the CPU op timing blocks and, in the
profiled runs, the scheduler split time and the DSP profile lines. This script turns those
into one row per log so both arms can be compared on the same footing.

    python sum-profiles.py ab /d/tmp/oasis-w5/w5c1-a1.log ...
    python sum-profiles.py breakdown /d/tmp/oasis-w5/w5c0-p_f32_a.log ...
"""
import re
import sys

SPLIT_RE = re.compile(r"ggml-sched-split id (\d+) backend (\S+) nodes (\d+) avg_us (\d+) calls (\d+)")
PROF_RE = re.compile(r"profile-op (\w+)\|.*\|usec (\d+)")
PROF_BATCH_RE = re.compile(r"profile-op OPBATCH\|----\|n-ops (\d+)\|.*\|usec (\d+)")
WINDOW_RE = re.compile(r"window f(\d+) T=(\d+) +(\d+) forwards +([\d.]+) ms total +([\d.]+) ms/forward +([\d.]+) ms cpu/forward")
FRAME_RE = re.compile(r"^f(\d{2}) +([-\d.]+) +([-\d.]+) +([-\d.]+) +([\d.]+) +([\d.]+)$")
WALL_RE = re.compile(r"frame f(\d+) wall +([\d.]+) ms host +([\d.]+) ms")
TIMING_RE = re.compile(r"ggml-cpu-op-timing (\w+) +(\d+) +([\d.]+) +([\d.]+)$")
TIMING_HEAD_RE = re.compile(r"ggml-cpu-op-timing graphs (\d+) threads (\d+) total_ms ([\d.]+)")
VAE_OPS = {"CONV_2D", "IM2COL"}


def read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def parse_window(lines):
    for line in lines:
        m = WINDOW_RE.search(line)
        if m:
            return {
                "frame": int(m.group(1)),
                "T": int(m.group(2)),
                "forwards": int(m.group(3)),
                "total_ms": float(m.group(4)),
                "per_forward_ms": float(m.group(5)),
                "cpu_per_forward_ms": float(m.group(6)),
            }
    return None


def parse_walls(lines):
    out = []
    for line in lines:
        m = WALL_RE.search(line)
        if m:
            out.append({"frame": int(m.group(1)), "wall_ms": float(m.group(2)), "host_ms": float(m.group(3))})
    return out


def parse_frames(lines):
    out = []
    for line in lines:
        m = FRAME_RE.match(line)
        if m:
            out.append({"frame": int(m.group(1)), "min": float(m.group(2)), "max": float(m.group(3)),
                        "psnr": float(m.group(4)), "ms": float(m.group(5))})
    return out


def parse_splits(lines):
    # one record per split id, from the last report window of the log
    window = {}
    for line in lines:
        m = SPLIT_RE.search(line)
        if m:
            split_id = int(m.group(1))
            window[split_id] = {"backend": m.group(2), "nodes": int(m.group(3)), "avg_us": int(m.group(4))}
    per_backend = {}
    for rec in window.values():
        b = per_backend.setdefault(rec["backend"], {"splits": 0, "us": 0})
        b["splits"] += 1
        b["us"] += rec["avg_us"]
    return per_backend


def parse_profile(lines):
    matmul = {"calls": 0, "us": 0}
    batches = {"calls": 0, "us": 0, "ops": 0}
    for line in lines:
        m = PROF_RE.search(line)
        if m:
            if m.group(1) == "MUL_MAT":
                matmul["calls"] += 1
                matmul["us"] += int(m.group(2))
            continue
        m = PROF_BATCH_RE.search(line)
        if m:
            batches["calls"] += 1
            batches["ops"] += int(m.group(1))
            batches["us"] += int(m.group(2))
    return matmul, batches


def parse_op_timing(lines):
    blocks = []
    cur = None
    for line in lines:
        m = TIMING_HEAD_RE.search(line)
        if m:
            if cur:
                blocks.append(cur)
            cur = {"total_ms": float(m.group(3)), "ops": {}}
            continue
        m = TIMING_RE.search(line)
        if m and cur is not None:
            cur["ops"][m.group(1)] = {"calls": int(m.group(2)), "ms": float(m.group(3))}
    if cur:
        blocks.append(cur)
    return blocks


def classify(blocks):
    dit = [b for b in blocks if not (VAE_OPS & set(b["ops"]))]
    vae = [b for b in blocks if VAE_OPS & set(b["ops"])]
    return dit, vae


def sum_ops(blocks):
    out = {}
    for b in blocks:
        for op, rec in b["ops"].items():
            slot = out.setdefault(op, {"calls": 0, "ms": 0.0})
            slot["calls"] += rec["calls"]
            slot["ms"] += rec["ms"]
    return out


def load(path):
    lines = read(path)
    window = parse_window(lines)
    blocks = parse_op_timing(lines)
    dit, vae = classify(blocks)
    return {
        "path": path,
        "lines": lines,
        "window": window,
        "walls": parse_walls(lines),
        "frames": parse_frames(lines),
        "splits": parse_splits(lines),
        "profile": parse_profile(lines),
        "blocks": blocks,
        "dit": dit,
        "vae": vae,
    }


def breakdown(recs):
    for r in recs:
        print(f"== {r['path']}")
        w = r["window"]
        if w:
            print(f"window f{w['frame']} T={w['T']} {w['forwards']} forwards "
                  f"{w['total_ms']:.1f} ms total {w['per_forward_ms']:.1f} ms/forward")
        for wall in r["walls"]:
            print(f"frame f{wall['frame']} wall {wall['wall_ms']:.1f} ms")
        for fr in r["frames"]:
            print(f"frame f{fr['frame']} psnr {fr['psnr']:.3f} dB [{fr['min']:.6f}, {fr['max']:.6f}]")
        if r["splits"]:
            parts = " ".join(f"{b} {v['splits']} splits {v['us'] / 1000.0:.1f} ms"
                             for b, v in sorted(r["splits"].items()))
            print(f"splits per graph: {parts}")
        matmul, batches = r["profile"]
        if matmul["calls"]:
            n = w["forwards"] if w else 1
            print(f"dsp matmul {matmul['calls']} calls {matmul['us'] / 1000.0:.1f} ms "
                  f"({matmul['us'] / 1000.0 / n:.1f} ms/forward, {matmul['us'] / matmul['calls'] / 1000.0:.3f} ms/call)")
        if batches["calls"]:
            print(f"dsp batches {batches['calls']} calls {batches['ops']} ops {batches['us'] / 1000.0:.1f} ms")
        dit_ops = sum_ops(r["dit"])
        vae_ops = sum_ops(r["vae"])
        if dit_ops:
            n = (w["forwards"] if w else len(r["dit"]))
            print(f"cpu ops, {len(r['dit'])} dit segments over {n} forwards, ms/forward: " +
                  " ".join(f"{op} {v['ms'] / n:.1f}" for op, v in
                           sorted(dit_ops.items(), key=lambda kv: -kv[1]["ms"])[:8]))
        if vae_ops:
            n = len(r["vae"])
            print(f"cpu ops, {len(r['vae'])} vae graphs, ms/frame: " +
                  " ".join(f"{op} {v['ms'] / n:.1f}" for op, v in
                           sorted(vae_ops.items(), key=lambda kv: -kv[1]["ms"])[:6]))
        print()


def ab(recs):
    rows = []
    for r in recs:
        w = r["window"]
        if not w:
            print(f"== {r['path']}: no window line")
            continue
        psnr = [f["psnr"] for f in r["frames"] if f["frame"] == w["frame"]]
        rows.append({"path": r["path"], "tag": r["path"].rsplit("/", 1)[-1],
                     "per_forward_ms": w["per_forward_ms"], "total_ms": w["total_ms"],
                     "psnr": psnr[0] if psnr else float("nan"),
                     "frame_wall_ms": min((f["wall_ms"] for f in r["walls"]), default=float("nan"))})
    print(f"{'log':34s} {'ms/forward':>11s} {'ms/frame':>9s} {'psnr dB':>8s}")
    for row in rows:
        print(f"{row['tag']:34s} {row['per_forward_ms']:11.1f} {row['frame_wall_ms']:9.1f} {row['psnr']:8.3f}")
    pairs = {}
    for row in rows:
        arm = row["tag"].split("-")[-1][:1]
        pairs.setdefault(arm, []).append(row["per_forward_ms"])
    means = {arm: sum(v) / len(v) for arm, v in pairs.items() if v}
    print()
    for arm, v in sorted(pairs.items()):
        print(f"arm {arm}: {len(v)} runs {[round(x, 1) for x in v]} mean {means[arm]:.1f} ms/forward")
    if len(means) == 2:
        lo, hi = sorted(means.values())
        print(f"pair mean ratio {hi / lo:.3f}x (slow/fast)")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    mode = sys.argv[1]
    recs = [load(p) for p in sys.argv[2:]]
    if mode == "breakdown":
        breakdown(recs)
    elif mode == "ab":
        ab(recs)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
