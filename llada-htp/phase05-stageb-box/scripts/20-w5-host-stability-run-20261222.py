#!/usr/bin/env python3
"""Run eight host IQ4_XS 128-token runs with the probe's per-step candidates enabled."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WT = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0")
PROBE = Path(r"D:\llada-w0\build-w0-probe\llada-token-probe.exe")
BIN = Path(r"D:\llada-w0\build-w0-probe\bin")
MODEL = Path(r"D:\llada-w0\out\w4_quants\iLLaDA-8B-Instruct-IQ4_XS-run1.gguf")
PROMPTS = WT / "llada-htp" / "phase02-quality" / "prompts" / "quality-prompts.json"
OUT = Path(r"D:\llada-w0\logs")
IDS = ["math", "code", "chat", "math2", "explain1", "dialogue2", "code2", "knowledge1"]


def main():
    prompts = {x["id"]: x["content"] for x in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    env = os.environ.copy()
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")
    for id in IDS:
        json_path = OUT / f"w5_20261222_host_iq4xs_off_{id}.json"
        log_path = OUT / f"w5_20261222_host_iq4xs_off_{id}.log"
        if json_path.exists() and json_path.stat().st_size > 1000:
            print("SKIP existing", id, flush=True)
            continue
        env["LLADA_PROBE_OUT"] = str(json_path)
        args = [
            str(PROBE), "-m", str(MODEL), "-p", prompts[id],
            "-ngl", "0", "-t", "16", "-c", "192", "-b", "160", "-ub", "160",
            "--diffusion-block-length", "32", "--diffusion-steps", "160",
            "--diffusion-algorithm", "4", "--temp", "0", "--top-k", "0",
            "--top-p", "1.0", "--seed", "1234", "--diffusion-greedy",
        ]
        print("START", id, flush=True)
        with log_path.open("wb") as log:
            rc = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print("DONE", id, "rc", rc, flush=True)
        if rc != 0 or not json_path.exists():
            return rc or 2
    print("ALL_HOST_STABILITY_RUNS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
