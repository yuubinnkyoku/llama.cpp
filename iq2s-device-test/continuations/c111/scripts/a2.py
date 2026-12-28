"""c111 A2: q6_K token_embd head N-chunk cap relaxation.

Same-session A/B: before profile (old c109/diag1 binary) vs after profile
(new c111 build with GGML_HEXAGON_C111_Q6_NC_CAP=1024, same session).
Then C1 clean (warm0, warm1, clean) with the cap ON for band/SHA gate.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

m.LOGS = HERE / "logs"
m.RESULT = m.LOGS / "a2.json"
m.D = "/data/local/tmp/c111"
m.WRAPPER_DEV = m.D + "/cli.sh"
OLD_ENV = "BIN=/data/local/tmp/c109/diag1/bin"
NEW_ENV = ("BIN=/data/local/tmp/c111/bin GGML_HEXAGON_C111_Q6_NC_CAP=1024 "
           "GGML_HEXAGON_C111_Q6_LOG=1")
SPEC = "--spec-type draft-dflash2 --spec-draft-n-max 15"
BAND_LOW = 23.22
BAND_HIGH = 25.67

m.STATE = {
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "status": "STARTED",
    "serial": m.SERIAL,
    "stages": {},
    "cap": 1024,
}


def sh(s):
    rc, out = m.sh(s)
    if rc:
        raise RuntimeError(out[:500])
    return out.strip()


def parse_profile(path: Path):
    """Return verify op sum (ms/verify), q6 head us/call and per-block verify stats."""
    blocks = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        b = re.search(r"HTP_OP_TIMING graph_compute_us=\d+ nodes=(\d+)", line)
        if b:
            blocks.append((int(b.group(1)), []))
            continue
        if blocks and " profile-op " in line and "|usec " in line:
            p = line.split(" profile-op ")[1].split("|")
            if p[0] != "OPBATCH":
                blocks[-1][1].append((p, int(line.split("|usec ")[1].split()[0])))
    verify = [ops for n, ops in blocks if n != 691][60:]
    q6 = []
    tot = 0
    for ops in verify:
        for p, t in ops:
            tot += t
            if p[0] == "MUL_MAT" and p[1].startswith("token_embd.weight ") and "q6_K" in p[4] and p[2].endswith(":16"):
                q6.append(t)
    out = {
        "blocks_total": len(blocks),
        "blocks_691": sum(1 for n, _ in blocks if n == 691),
        "verify_blocks": len(verify),
        "verify_op_ms": tot / 1000.0 / 42.0,
        "q6_calls": len(q6),
        "q6_us_mean": (sum(q6) / len(q6)) if q6 else None,
    }
    return out


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196"
    assert sh("getprop ro.serialno") == m.SERIAL
    a1 = json.loads((m.LOGS / "a1.json").read_text(encoding="utf-8"))
    assert a1.get("status") == "PASS", a1.get("status")

    # before profile: old baseline binary
    for suf in ["warm0", "warm1"]:
        m.run_cli("c111-a2-before-" + suf, True, SPEC, False, extra_env=OLD_ENV)
    before = m.run_cli("c111-a2-before-profile", True, SPEC, True, extra_env=OLD_ENV)
    assert before["rc"] == before["pull_rc"] == before["guarded"] == before["killed"] == 0
    assert before["response_sha256"] == m.C103_A2_SHA

    # after profile: new build, cap 1024
    for suf in ["warm0", "warm1"]:
        m.run_cli("c111-a2-after-" + suf, True, SPEC, False, extra_env=NEW_ENV)
    after = m.run_cli("c111-a2-after-profile", True, SPEC, True, extra_env=NEW_ENV)
    assert after["rc"] == after["pull_rc"] == after["guarded"] == after["killed"] == 0
    assert after["response_sha256"] == m.C103_A2_SHA

    pb = parse_profile(m.LOGS / "c111-a2-before-profile" / "run" / "err.txt")
    pa = parse_profile(m.LOGS / "c111-a2-after-profile" / "run" / "err.txt")
    m.STATE["before_profile"] = pb
    m.STATE["after_profile"] = pa
    m.STATE["op_sum_delta_ms"] = pa["verify_op_ms"] - pb["verify_op_ms"]
    m.STATE["q6_delta_us"] = pa["q6_us_mean"] - pb["q6_us_mean"]
    m.STATE["q6_delta_pct"] = 100.0 * (pa["q6_us_mean"] / pb["q6_us_mean"] - 1.0)
    m.save()

    # clean measurement with cap ON
    for suf in ["warm0", "warm1"]:
        m.run_cli("c111-a2-clean-" + suf, True, SPEC, False, extra_env=NEW_ENV)
    clean = m.run_cli("c111-a2-clean-clean", True, SPEC, False, extra_env=NEW_ENV)
    assert clean["rc"] == clean["pull_rc"] == clean["guarded"] == clean["killed"] == 0
    assert clean["response_sha256"] == m.C103_A2_SHA
    assert (clean["common_acc_tokens"], clean["common_gen_tokens"], clean["common_gen_drafts"],
            clean["common_acc_drafts"]) == (34, 630, 42, 19)
    assert clean["common_mean_len"] == 1.81
    ev = clean["eval_ms_per_token"]
    ss = clean.get("spec_stats") or {}
    cyc = ev * ss.get("mean_acc_len_unrounded")
    m.STATE["clean_eval_ms_per_token"] = ev
    m.STATE["clean_cycle_ms"] = cyc
    m.STATE["clean_D_g_ms"] = ss.get("D_g_ms_per_call")
    m.STATE["clean_C16"] = (cyc - ss["D_g_ms_per_call"]) / m.C103_T
    m.STATE["clean_band_ok"] = BAND_LOW <= ev <= BAND_HIGH
    m.STATE["clean_sha_accept_ok"] = True
    m.STATE["status"] = "PASS" if m.STATE["clean_band_ok"] else "BAND_FAIL"
    m.save()
    print("A2", m.STATE["status"], "before", pb, "after", pa,
          "delta_ms", m.STATE["op_sum_delta_ms"], "q6_us", m.STATE["q6_delta_us"], flush=True)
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
    print("C111_A2_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
