#!/usr/bin/env python3
"""Run the remaining five host Q6_K 128-token runs for W5 Task A.

The existing W3 host Q6_K off runs (math, chat, knowledge1) are the other three.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

WT = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0")
PROBE = Path(r"D:\llada-w0\build-w0-probe\llada-token-probe.exe")
BIN = Path(r"D:\llada-w0\build-w0-probe\bin")
MODEL = Path(r"D:\llada-w0\out\q6_K\iLLaDA-8B-Instruct-Q6_K-run1.gguf")
PROMPTS = WT / "llada-htp" / "phase02-quality" / "prompts" / "quality-prompts.json"
OUT = Path(r"D:\llada-w0\logs")
IDS = ["code", "math2", "explain1", "dialogue2", "code2"]


def main():
    prompts = {x["id"]: x["content"] for x in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    env = os.environ.copy()
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")
    for id in IDS:
        json_path = OUT / f"w5_20261222_host_q6_off_{id}.json"
        log_path = OUT / f"w5_20261222_host_q6_off_{id}.log"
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
    print("ALL_HOST_Q6_RUNS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
