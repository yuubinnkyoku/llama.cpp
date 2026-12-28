"""c112 B1 control: host plain decode (C0, no draft) token sequence vs device C0 SHA."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

LOGS = HERE / "logs"
CLI = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c112\build\c112-host\bin\llama-cli.exe")
TQ4 = r"D:\models\c97\LFM3-1.7B-QAD-Q4_0.gguf"
TQ8 = r"D:\models\c112\LFM3-1.7B-Q8_0.gguf"


def run(tag, model):
    outdir = LOGS / tag
    outdir.mkdir(parents=True, exist_ok=True)
    pt = (HERE / "prompts" / "jp_capital.txt").read_text(encoding="utf-8")
    args = [str(CLI), "-m", model, "-ngl", "99", "-c", "2048", "-n", "128",
            "--temp", "0", "-p", pt.rstrip("\r\n"), "-st", "--perf", "-v"]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
    (outdir / "out.txt").write_bytes(p.stdout)
    (outdir / "err.txt").write_bytes(p.stderr)
    resp = m.extract_response(p.stdout.decode("utf-8", "replace"), pt.rstrip("\r\n"))
    if resp is None:
        print("no response", tag)
        return
    (outdir / "response.txt").write_text(resp, encoding="utf-8")
    h = hashlib.sha256(resp.encode("utf-8")).hexdigest()
    print(tag, "rc", p.returncode, "sha", h, "chars", len(resp),
          "match_c0_device", h == m.C103_A0_SHA)


if __name__ == "__main__":
    run("c112-b1-c0-tq4", TQ4)
    run("c112-b1-c0-tq8", TQ8)
