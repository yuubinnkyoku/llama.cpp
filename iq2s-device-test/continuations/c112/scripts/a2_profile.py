"""c112 A2: q6_K token_embd head N-chunk cap profiles (main metric = OP_TIMING per-op us).

One profile run per env (baseline env OFF, then GGML_HEXAGON_C111_Q6_NC_CAP=1024/2048/8192).
All runs use the same c111 build (BIN=/data/local/tmp/c111/bin).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

m.LOGS = HERE / "logs"
m.RESULT = m.LOGS / "a2.json"
m.D = "/data/local/tmp/c112"
m.WRAPPER_DEV = m.D + "/cli.sh"
BIN = "/data/local/tmp/c111/bin"
SPEC = "--spec-type draft-dflash2 --spec-draft-n-max 15"
WA_BYTES = 215040000 + 8323072  # 223,363,072 B per q6 head call (c107 audit W+A)

ENVS = [
    ("base", "BIN=" + BIN + " GGML_HEXAGON_C111_Q6_LOG=1"),
    ("cap1024", "BIN=" + BIN + " GGML_HEXAGON_C111_Q6_LOG=1 GGML_HEXAGON_C111_Q6_NC_CAP=1024"),
    ("cap2048", "BIN=" + BIN + " GGML_HEXAGON_C111_Q6_LOG=1 GGML_HEXAGON_C111_Q6_NC_CAP=2048"),
    ("cap8192", "BIN=" + BIN + " GGML_HEXAGON_C111_Q6_LOG=1 GGML_HEXAGON_C111_Q6_NC_CAP=8192"),
]

m.STATE = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "STARTED",
           "stages": {}, "profiles": {}}


def parse_profile(path: Path):
    """q6 head per-op stats + solver chosen values from the profile err.txt."""
    text = path.read_text(encoding="utf-8", errors="replace")
    q6_us = []
    q6_vtcm = set()
    for line in text.splitlines():
        if " profile-op " not in line or "|usec " not in line:
            continue
        if "profile-op MUL_MAT|token_embd.weight " not in line:
            continue
        if "q6_K x f32" not in line or "-> 128000:16" not in line:
            continue
        us = int(line.split("|usec ")[1].split()[0])
        q6_us.append(us)
        mm = re.search(r"vtcm (\d+)", line)
        if mm:
            q6_vtcm.add(int(mm.group(1)))
    sol = []
    for line in text.splitlines():
        if "c111 q6nc" in line:
            sol.append(line.strip())
    out = {"q6_calls": len(q6_us),
           "q6_us_mean": (sum(q6_us) / len(q6_us)) if q6_us else None,
           "q6_us_min": min(q6_us) if q6_us else None,
           "q6_us_max": max(q6_us) if q6_us else None,
           "q6_vtcm": sorted(q6_vtcm),
           "solver_lines": sol}
    if q6_us:
        out["q6_GBs_WA"] = WA_BYTES / (sum(q6_us) / len(q6_us)) / 1000.0
    return out


def run_audit(tag):
    err = m.LOGS / tag / "run" / "err.txt"
    try:
        r = subprocess.run([sys.executable, str(HERE / "scripts" / "audit.py"), str(err)],
                           cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=600)
        out = r.stdout.decode("utf-8", "replace")
        (m.LOGS / (tag + ".audit.out.txt")).write_text(out, encoding="utf-8")
        ap = m.LOGS / (tag + ".audit.json")
        if ap.is_file():
            return json.loads(ap.read_text(encoding="utf-8"))
    except Exception as e:
        print("audit error", tag, e, flush=True)
    return None


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196"
    a1 = json.loads((m.LOGS / "a1-time.json").read_text(encoding="utf-8"))
    assert a1.get("status") == "PASS", a1.get("status")

    for name, env in ENVS:
        tag = "c112-a2-" + name + "-profile"
        assert not (m.LOGS / tag).exists(), tag
        x = m.run_cli(tag, True, SPEC, True, extra_env=env)
        assert x["rc"] == x["pull_rc"] == x["guarded"] == x["killed"] == 0, x
        assert x["response_sha256"] == m.C103_A2_SHA, x["response_sha256"]
        assert (x["common_acc_tokens"], x["common_gen_tokens"], x["common_gen_drafts"],
                x["common_acc_drafts"]) == (34, 630, 42, 19), x
        assert x["common_mean_len"] == 1.81
        p = parse_profile(m.LOGS / tag / "run" / "err.txt")
        au = run_audit(tag)
        if au:
            p["audit_verify_op_ms"] = au.get("verify", {}).get("op_ms")
            p["audit_verify_mat_ms"] = au.get("verify", {}).get("mat_ms")
        m.STATE["profiles"][name] = p
        m.STATE["stages"][tag] = {"eval_ms_per_token": x.get("eval_ms_per_token"),
                                  "eval_tps": x.get("eval_tps"),
                                  "sha": x.get("response_sha256"),
                                  "guarded": x.get("guarded"), "killed": x.get("killed")}
        m.save()
        print("PROFILE", name, "q6_us", p.get("q6_us_mean"), "GBs", p.get("q6_GBs_WA"),
              "calls", p.get("q6_calls"), "vtcm", p.get("q6_vtcm"),
              "solver", p.get("solver_lines")[:1], "op_ms", p.get("audit_verify_op_ms"),
              flush=True)
    m.STATE["status"] = "DONE"
    m.save()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        import traceback
        print(traceback.format_exc(), flush=True)
        m.STATE["status"] = "EXCEPTION"
        m.STATE["exception"] = traceback.format_exc()
        m.save()
        rc = 1
    m.STATE["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m.save()
    print("C112_A2_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
