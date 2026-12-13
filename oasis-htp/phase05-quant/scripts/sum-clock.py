"""Summarize the W5 clock traces against the run markers of a W5 script log.

The clock trace holds one f/m/w line per second. The script log holds "== run <tag> ..."
and "== run <tag> rc ..." markers with the wall clock of each run. This script slices the
trace by those markers and prints the clock range of every run, so a run that hit a doze
or a thermal step can be spotted before its numbers are used.

    python sum-clock.py --log /d/tmp/oasis-w5/c1.txt --clock /d/tmp/oasis-w5/w5c1.clock.txt
"""
import argparse
import datetime as dt
import statistics


def parse_clock(path):
    samples = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                t = dt.datetime.strptime(parts[0], "%H:%M:%S").time()
            except ValueError:
                continue
            if parts[1] == "f" and len(parts) >= 5:
                samples.append({"t": t, "cpu": [int(v) for v in parts[2:6]]})
            elif parts[1] == "w" and len(parts) >= 3:
                samples.append({"t": t, "wake": parts[2]})
    return samples


def parse_runs(path):
    runs = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("== run "):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            tag = parts[2]
            tail = line.rstrip().rsplit(" at ", 1)
            if len(tail) != 2:
                continue
            try:
                t = dt.datetime.strptime(tail[1].strip(), "%H:%M:%S").time()
            except ValueError:
                continue
            slot = runs.setdefault(tag, {})
            slot["rc" if parts[3] == "rc" else "start"] = t
    return runs


def in_window(t, start, end):
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--clock", required=True)
    args = ap.parse_args()
    clock = parse_clock(args.clock)
    runs = parse_runs(args.log)
    print(f"{'run':12s} {'samples':>7s} {'cpu0 min':>9s} {'med':>9s} {'max':>9s} {'awake':>6s}")
    for tag in sorted(runs, key=lambda k: runs[k].get("start", dt.time(0, 0))):
        slot = runs[tag]
        if "start" not in slot or "rc" not in slot:
            print(f"{tag:12s} marker missing")
            continue
        window = [s for s in clock if "cpu" in s and in_window(s["t"], slot["start"], slot["rc"])]
        wake = [s for s in clock if "wake" in s and in_window(s["t"], slot["start"], slot["rc"])]
        if not window:
            print(f"{tag:12s} no clock samples")
            continue
        c0 = [s["cpu"][0] for s in window]
        slept = sum(1 for s in wake if s["wake"] != "Awake")
        print(f"{tag:12s} {len(window):7d} {min(c0) / 1e3:9.2f} {statistics.median(c0) / 1e3:9.2f} {max(c0) / 1e3:9.2f} {len(wake) - slept:6d}")
        print(f"  cpu0 range {min(c0)} to {max(c0)} kHz, samples not Awake {slept} of {len(wake)}")


if __name__ == "__main__":
    main()
