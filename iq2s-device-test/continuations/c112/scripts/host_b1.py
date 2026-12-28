"""c112 B1: host (CPU) DFlash2 recording runs for target x draft precision combos.

Uses the c112 host build (build/c112-host, MSVC CPU) and the same 5 prompts.
Recording: GGML_C111_RECORD_PATH -> logs/c112-b1-<combo>/<prompt>/record.jsonl
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

LOGS = HERE / "logs"
CLI = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c112\build\c112-host\bin\llama-cli.exe")
PROMPTS = ["jp_capital", "en_capital", "math", "en_free", "jp_short"]
SPEC = ["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15"]

TQ4 = r"D:\models\c97\LFM3-1.7B-QAD-Q4_0.gguf"
TQ8 = r"D:\models\c112\LFM3-1.7B-Q8_0.gguf"
TF16 = r"D:\models\c112\LFM3-1.7B-F16.gguf"
DQ4 = r"D:\models\c99\LFM3-1.7B-DFlash2-Q4_0.gguf"
DQ8 = r"D:\models\c99\LFM3-1.7B-DFlash2-Q8_0.gguf"
DBF16 = r"D:\models\c98\official_gguf_ref\LFM3-1.7B-DFlash2-BF16.gguf"

COMBOS = {
    "tq4_dq4": (TQ4, DQ4),
    "tq4_dq8": (TQ4, DQ8),
    "tq4_dbf16": (TQ4, DBF16),
    "tq8_dq4": (TQ8, DQ4),
    "tq8_dq8": (TQ8, DQ8),
    "tq8_dbf16": (TQ8, DBF16),
    "tf16_dq4": (TF16, DQ4),
    "tf16_dq8": (TF16, DQ8),
    "tf16_dbf16": (TF16, DBF16),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_one(combo, prompt):
    target, draft = COMBOS[combo]
    outdir = LOGS / ("c112-b1-" + combo) / prompt
    outdir.mkdir(parents=True, exist_ok=True)
    rec = outdir / "record.jsonl"
    if rec.exists():
        rec.unlink()
    prompt_text = (HERE / "prompts" / (prompt + ".txt")).read_text(encoding="utf-8").rstrip("\r\n")
    env = os.environ.copy()
    env["GGML_C111_RECORD_PATH"] = str(rec)
    args = [str(CLI), "-m", target, "-ngl", "99", "-c", "2048", "-n", "128",
            "--temp", "0", "-p", prompt_text, "-st", "--perf", "-v", "-md", draft] + SPEC
    t0 = time.time()
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=7200, env=env, cwd=str(outdir))
    wall = time.time() - t0
    (outdir / "out.txt").write_bytes(p.stdout)
    (outdir / "err.txt").write_bytes(p.stderr)
    outt = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    prompt_text2 = (HERE / "prompts" / (prompt + ".txt")).read_text(encoding="utf-8")
    resp = m.extract_response(outt, prompt_text2.rstrip("\r\n"))
    if resp is not None:
        (outdir / "response.txt").write_text(resp, encoding="utf-8")
    d = {"combo": combo, "prompt": prompt, "rc": p.returncode, "wall_s": round(wall, 1),
         "target": target, "draft": draft}
    d.update(m.parse_eval(err))
    if resp is not None:
        d["response_sha256"] = hashlib.sha256(resp.encode("utf-8")).hexdigest()
        d["response_chars"] = len(resp)
    d["spec_stats"] = m.parse_spec_stats(err)
    d["record_bytes"] = rec.stat().st_size if rec.exists() else 0
    d["record_lines"] = sum(1 for _ in rec.open("rb")) if rec.exists() else 0
    (outdir / "parsed.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def main():
    which = sys.argv[1:] if len(sys.argv) > 1 else list(COMBOS)
    summary_path = LOGS / "host-b1-summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"combos": {}}
    for combo in which:
        if combo not in COMBOS:
            print("unknown combo", combo)
            continue
        target, draft = COMBOS[combo]
        assert Path(target).is_file(), target
        assert Path(draft).is_file(), draft
        cs = summary["combos"].setdefault(combo, {"prompts": {}})
        for prompt in PROMPTS:
            outdir = LOGS / ("c112-b1-" + combo) / prompt
            if (outdir / "parsed.json").exists():
                d = json.loads((outdir / "parsed.json").read_text(encoding="utf-8"))
            else:
                d = run_one(combo, prompt)
            cs["prompts"][prompt] = {k: d.get(k) for k in
                                     ["rc", "wall_s", "eval_ms_per_token", "eval_tps",
                                      "common_acc_tokens", "common_gen_tokens", "common_acc_drafts",
                                      "common_gen_drafts", "common_mean_len", "response_sha256",
                                      "record_lines"]}
            ss = d.get("spec_stats") or {}
            cs["prompts"][prompt]["mean_acc_len_unrounded"] = ss.get("mean_acc_len_unrounded")
            print(combo, prompt, "rc", d.get("rc"), "mean", ss.get("mean_acc_len_unrounded"),
                  "acc", d.get("common_acc_tokens"), "/", d.get("common_gen_tokens"),
                  "wall", d.get("wall_s"), flush=True)
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
