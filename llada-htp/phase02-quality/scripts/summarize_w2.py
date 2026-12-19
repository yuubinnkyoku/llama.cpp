#!/usr/bin/env python3
"""Merge W2 metrics, mechanical flags, and manual verdicts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(r"D:\llada-w0\device\w2-results")
LOGS = Path(r"D:\llada-w0\logs")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w2-quality-summary.json"


def token_hash(data):
    ids = data["output_tokens"][data["n_input"] :]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def main():
    manual = json.loads((LOGS / "w2-manual-labels.json").read_text())
    evals = {}
    for fn in ("w2-eval-q4.json", "w2-eval-q6.json", "w2-eval-q6-128.json",
               "w2-eval-q4-128.json", "w2-eval-q6-cpu8.json",
               "w2-eval-host-bf16.json", "w2-eval-q6check.json"):
        p = LOGS / fn
        if p.exists():
            evals.update(json.loads(p.read_text())["runs"])
    out = {}
    for tag, ev in evals.items():
        metrics_path = RESULTS / f"{tag}.metrics.txt"
        if tag.startswith("w2-host-bf16-"):
            log_path = LOGS / f"{tag}.log"
            data_path = LOGS / f"{tag}.json"
            metrics = {}
            host_progress = (LOGS / "w2-host-bf16-progress.txt").read_text()
            prompt_name = tag.rsplit("-", 1)[-1]
            hit = re.search(
                rf"^\S+ {re.escape(prompt_name)} rc=0 elapsed_s=([\d,.]+)$",
                host_progress,
                re.MULTILINE,
            )
            if not hit:
                continue
            wall_ms = round(float(hit.group(1).replace(",", "")) * 1000)
        else:
            log_path = RESULTS / f"{tag}.log"
            data_path = RESULTS / f"{tag}.json"
            if not metrics_path.exists() or not log_path.exists():
                continue
            metrics = dict(x.split("=", 1) for x in metrics_path.read_text().splitlines() if "=" in x)
            wall_ms = int(metrics["wall_ms"])
        log = log_path.read_text(errors="replace")
        m = re.search(r"total time:([0-9.]+)ms", log) or re.search(r"total time: ([\d.]+)ms", log)
        nf = log.count("diffusion step:")
        d = json.loads(data_path.read_text())
        out[tag] = {
            "manual_verdict": manual.get(tag, {}).get("verdict"),
            "manual_note": manual.get(tag, {}).get("note", ""),
            "machine_verdict": ev["machine_verdict"],
            "flags": ev["flags"],
            "max_same_token_run": ev["max_same_token_run"],
            "max_repeated_block_count": ev["max_repeated_block_count"],
            "max_repeated_alpha_block_count": ev["max_repeated_alpha_block_count"],
            "repeated_3gram_positions": ev["repeated_3gram_positions"],
            "word_join_count": ev["word_join_count"],
            "n_tokens": ev["n_tokens"],
            "generated_token_sha256": token_hash(d),
            "n_forward": nf,
            "total_ms": float(m.group(1)) if m else None,
            "per_forward_ms": round(float(m.group(1)) / nf, 2) if m and nf else None,
            "wall_ms": wall_ms,
            "mem_before_kb": int(metrics["mem_before_kb"]) if "mem_before_kb" in metrics else None,
            "mem_after_kb": int(metrics["mem_after_kb"]) if "mem_after_kb" in metrics else None,
            "peak_swap_kb": int(metrics["peak_swap_kb"]) if "peak_swap_kb" in metrics else None,
            "text": ev["text"],
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT, len(out), "runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
