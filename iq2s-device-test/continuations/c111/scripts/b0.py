"""c111 B0: env-gated diagnostic recording run (greedy draft-dflash2).

Records per-cycle lattice (cand / score / draft) and accepted target tokens.
Prompts: jp_capital (existing 42 cycles), en_capital, math, en_free, jp_short.
Run from continuations/c111 under gate with --project c111.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path.cwd()
C96 = Path(r"D:\ghq\github.com\yuubinnkyoku\llama.cpp-c96")
sys.path.insert(0, str(C96 / "iq2s-device-test" / "continuations" / "c109" / "scripts"))
import c109_run as m

m.LOGS = HERE / "logs"
m.RESULT = m.LOGS / "b0.json"
m.D = "/data/local/tmp/c111"
m.WRAPPER_DEV = m.D + "/cli.sh"
NEW_BIN = "/data/local/tmp/c111/bin"
B0_DEV = "/data/local/tmp/c111/b0"

PROMPTS = ["jp_capital", "en_capital", "math", "en_free", "jp_short"]
SPEC = "--spec-type draft-dflash2 --spec-draft-n-max 15"

m.STATE = {
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "status": "STARTED",
    "serial": m.SERIAL,
    "stages": {},
    "prompts": PROMPTS,
}


def sh(s):
    rc, out = m.sh(s)
    if rc:
        raise RuntimeError("adb shell failed: " + out[:500])
    return out.strip()


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196"
    assert sh("getprop ro.serialno") == m.SERIAL
    sh("mkdir -p " + B0_DEV)
    for name in PROMPTS:
        local = HERE / "prompts" / (name + ".txt")
        dev = B0_DEV + "/" + name + ".txt"
        rc, out = m.adb(["push", str(local), dev])
        assert rc == 0, out
        m.PROMPT_DEV = dev
        m.PROMPT_LOCAL = local
        rec_dev = B0_DEV + "/" + name + ".jsonl"
        tag = "c111-b0-" + name
        assert not (m.LOGS / tag).exists(), tag
        extra_env = "BIN=" + NEW_BIN + " GGML_C111_RECORD_PATH=" + rec_dev
        x = m.run_cli(tag, True, SPEC, False, extra_env=extra_env)
        assert x["rc"] == x["pull_rc"] == x["guarded"] == x["killed"] == 0, x
        # pull the record file
        outpath = m.LOGS / tag / "record.jsonl"
        rc, out = m.adb(["pull", rec_dev, str(outpath)], timeout=300)
        (m.LOGS / tag / "pull-record.log").write_bytes(out)
        assert rc == 0 and outpath.is_file(), out
        x["record_path"] = str(outpath)
        x["record_bytes"] = outpath.stat().st_size
        x["record_lines"] = sum(1 for _ in outpath.open("rb"))
        m.STATE["stages"][tag] = x
        m.STATE["prompts_summary"] = m.STATE.get("prompts_summary", {})
        m.STATE["prompts_summary"][name] = {
            "tag": tag,
            "response_sha256": x.get("response_sha256"),
            "eval_ms_per_token": x.get("eval_ms_per_token"),
            "common_acc_tokens": x.get("common_acc_tokens"),
            "common_gen_tokens": x.get("common_gen_tokens"),
            "common_acc_drafts": x.get("common_acc_drafts"),
            "common_gen_drafts": x.get("common_gen_drafts"),
            "common_mean_len": x.get("common_mean_len"),
            "record_lines": x["record_lines"],
        }
        m.save()
    m.STATE["status"] = "DONE"
    m.save()
    print("B0_DONE", flush=True)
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
    print("C111_B0_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
