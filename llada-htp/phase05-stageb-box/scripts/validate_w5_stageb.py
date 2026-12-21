#!/usr/bin/env python3
"""Validate W5 Stage B k3 (2 repeats) and k2/k5 sensitivity runs."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

RES = Path(r"D:\llada-w0\device\w5-stageb-results-20261222")
EV = Path(__file__).resolve().parents[1] / "evidence"
OUT = EV / "w5-20261222-stageb-validation.json"
W41 = EV.parents[1] / "phase04-speed" / "evidence" / "w41-validation-20261222.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
REPS = {3: [1, 2], 5: [1, 2], 2: [1]}
EVENT = re.compile(
    r"diffusion step early stop: block=(\d+) step=(\d+) k=(\d+) finalized=(\d+) skipped_steps=(\d+)"
)
SUMMARY = re.compile(r"diffusion step early stop summary: k=(\d+) blocks=(\d+) finalized_tokens=(\d+)")
SWAP_LIMIT = 1536 * 1024


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def gen(d):
    return d["output_tokens"][d["n_input"] :]


def h(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def total_ms(p):
    m = re.search(r"total time: ([\d.]+)ms", p.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def main():
    w41 = {r["prompt"]: r for r in load(W41)["rows"]}
    out = {}
    for k in [3, 5, 2]:
        rows = []
        for id in IDS:
            reps = REPS[k]
            ds = [load(RES / f"w5_20261222_stageb_k{k}_r{r}_{id}.json") for r in reps]
            ms = [
                dict(x.split("=", 1) for x in (RES / f"w5_20261222_stageb_k{k}_r{r}_{id}.metrics.txt").read_text().splitlines() if "=" in x)
                for r in reps
            ]
            logs = [(RES / f"w5_20261222_stageb_k{k}_r{r}_{id}.log").read_text(errors="replace") for r in reps]
            events = [
                dict(zip(["block", "step", "k", "finalized", "skipped_steps"], map(int, m)))
                for m in EVENT.findall(logs[0])
            ]
            sums = [tuple(map(int, m)) for m in SUMMARY.findall(logs[0])]
            d = ds[0]
            ids = gen(d)
            row = {
                "prompt": id,
                "hash": h(ids),
                "hashes_all_equal": all(gen(x) == ids for x in ds),
                "n_forward": d.get("n_forward"),
                "n_output_tokens": d.get("n_output_tokens"),
                "first_eos_position": d.get("first_eos_position"),
                "early_stopped": d.get("early_stopped"),
                "ends_with_eos": bool(ids and ids[-1] == 2),
                "total_ms": total_ms(RES / f"w5_20261222_stageb_k{k}_r1_{id}.log"),
                "wall_ms": int(ms[0]["wall_ms"]),
                "rc": int(ms[0]["rc"]),
                "peak_swap_kb": int(ms[0]["peak_swap_kb"]),
                "events": events,
                "summary": sums,
                "w41_on_n_forward": w41[id]["on_n_forward"],
                "w41_on_total_ms": w41[id]["on_total_ms"],
                "w41_on_wall_ms": w41[id]["on_wall_ms"],
                "forward_delta_vs_w41on": (w41[id]["on_n_forward"] or 0) - (d.get("n_forward") or 0),
            }
            rows.append(row)
        out[str(k)] = {
            "rows": rows,
            "checks": {
                "all_hashes_equal": all(r["hashes_all_equal"] for r in rows),
                "all_rc0": all(r["rc"] == 0 for r in rows),
                "all_swap_ok": all(r["peak_swap_kb"] <= SWAP_LIMIT for r in rows),
                "all_eos_consistent": all((not r["early_stopped"]) or r["ends_with_eos"] for r in rows),
                "repeats": len(REPS[k]),
            },
            "aggregate": {
                "median_total_ms": statistics.median(r["total_ms"] for r in rows),
                "median_wall_ms": statistics.median(r["wall_ms"] for r in rows),
                "mean_total_ms": statistics.mean(r["total_ms"] for r in rows),
                "mean_wall_ms": statistics.mean(r["wall_ms"] for r in rows),
                "total_forward": sum(r["n_forward"] for r in rows),
                "forward_delta_vs_w41on": sum(r["forward_delta_vs_w41on"] for r in rows),
                "n_eos": sum(1 for r in rows if r["first_eos_position"] >= 0),
                "early_stop_blocks": sum(len(r["events"]) for r in rows),
                "finalized_tokens": sum(e["finalized"] for r in rows for e in r["events"]),
            },
        }
        all_totals, all_walls, all_forward = [], [], 0
        all_events, all_finalized = 0, 0
        for rep in REPS[k]:
            for id in IDS:
                p = RES / f"w5_20261222_stageb_k{k}_r{rep}_{id}.log"
                all_totals.append(total_ms(p))
                mp = RES / f"w5_20261222_stageb_k{k}_r{rep}_{id}.metrics.txt"
                all_walls.append(int(dict(x.split("=", 1) for x in mp.read_text().splitlines() if "=" in x)["wall_ms"]))
                dp = RES / f"w5_20261222_stageb_k{k}_r{rep}_{id}.json"
                all_forward += load(dp)["n_forward"]
                lp = RES / f"w5_20261222_stageb_k{k}_r{rep}_{id}.log"
                es = EVENT.findall(lp.read_text(errors="replace"))
                all_events += len(es)
                all_finalized += sum(int(e[3]) for e in es)
        out[str(k)]["aggregate_all_runs"] = {
            "n": len(all_totals),
            "median_total_ms": statistics.median(all_totals),
            "median_wall_ms": statistics.median(all_walls),
            "mean_total_ms": statistics.mean(all_totals),
            "mean_wall_ms": statistics.mean(all_walls),
            "total_forward": all_forward,
            "early_stop_blocks": all_events,
            "finalized_tokens": all_finalized,
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for k in ["3", "5", "2"]:
        print("=== k", k, out[k]["checks"])
        for r in out[k]["rows"]:
            print(r["prompt"], "fwd", r["n_forward"], "out", r["n_output_tokens"], "eos", r["first_eos_position"],
                  "total", round(r["total_ms"], 1), "wall", r["wall_ms"], "delta", r["forward_delta_vs_w41on"],
                  "events", len(r["events"]), "same", r["hashes_all_equal"])
        print(out[k]["aggregate"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
