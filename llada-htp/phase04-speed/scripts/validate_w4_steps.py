#!/usr/bin/env python3
"""W4 Task A: validate Q6_K steps/block sweep repeats and report medians."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

RES = Path(r"D:\llada-w0\device\w4-results")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w4-steps-validation.json"
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]
SPBS = [32, 24, 16, 12, 8]


def load(path):
    return json.loads(path.read_text())


def gen(d):
    return d["output_tokens"][d["n_input"] :]


def sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def total_ms(path):
    hit = re.search(r"total time: ([\d.]+)ms", path.read_text(errors="replace"))
    return float(hit.group(1)) if hit else None


def mfile(tag):
    return dict(x.split("=", 1) for x in (RES / f"{tag}.metrics.txt").read_text().splitlines() if "=" in x)


def main():
    out = {"sets": {}}
    for spb in SPBS:
        rows = []
        for id in IDS:
            es = []
            for rep in (1, 2, 3):
                tag = f"w4_step_s{spb}_r{rep}_{id}"
                d = load(RES / f"{tag}.json")
                ids = gen(d)
                m = mfile(tag)
                es.append({
                    "rep": rep,
                    "hash": sha_ids(ids),
                    "n_forward": d.get("n_forward"),
                    "n_output_tokens": d.get("n_output_tokens"),
                    "early_stop_enabled": d.get("early_stop_enabled"),
                    "first_eos_position": d.get("first_eos_position"),
                    "total_ms": total_ms(RES / f"{tag}.log"),
                    "wall_ms": int(m["wall_ms"]),
                    "peak_swap_kb": int(m["peak_swap_kb"]),
                    "rc": int(m["rc"]),
                })
            hashes = [e["hash"] for e in es]
            rows.append({"prompt": id, "runs": es, "identical_hashes": len(set(hashes)) == 1})
        all_runs = [r for row in rows for r in row["runs"]]
        per_prompt_total = [statistics.median([e["total_ms"] for e in row["runs"]]) for row in rows]
        per_prompt_wall = [statistics.median([e["wall_ms"] for e in row["runs"]]) for row in rows]
        per_prompt_fwd = [statistics.median([e["total_ms"] / e["n_forward"] for e in row["runs"]]) for row in rows]
        s = {
            "expected_forward": 4 * spb + 1,
            "rows": rows,
            "all_hashes_identical": all(r["identical_hashes"] for r in rows),
            "all_forward_ok": all(e["n_forward"] == 4 * spb + 1 for e in all_runs),
            "all_rc0": all(e["rc"] == 0 for e in all_runs),
            "max_peak_swap_kb": max(e["peak_swap_kb"] for e in all_runs),
            "median_total_ms_all24": statistics.median(e["total_ms"] for e in all_runs),
            "median_wall_ms_all24": statistics.median(e["wall_ms"] for e in all_runs),
            "median_per_prompt_total3_ms": statistics.median(per_prompt_total),
            "median_per_prompt_wall3_ms": statistics.median(per_prompt_wall),
            "median_per_forward_ms": statistics.median(per_prompt_fwd),
            "per_prompt_median_total_ms": per_prompt_total,
            "per_prompt_median_wall_ms": per_prompt_wall,
        }
        out["sets"][str(spb)] = s
        print(f"s{spb}: hashes={s['all_hashes_identical']} fwd={s['all_forward_ok']} "
              f"rc0={s['all_rc0']} swapmax={s['max_peak_swap_kb']} "
              f"total_med24={s['median_total_ms_all24']:.1f} wall_med24={s['median_wall_ms_all24']:.1f} "
              f"total_perpromptmed={s['median_per_prompt_total3_ms']:.1f} "
              f"wall_perpromptmed={s['median_per_prompt_wall3_ms']:.1f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
