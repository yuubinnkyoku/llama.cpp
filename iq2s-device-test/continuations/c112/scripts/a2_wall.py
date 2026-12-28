"""c112 A2 wall C1 reference window with the best q6 cap env (warm0+warm1+clean).

Run after >=10 min cooling since the last window and with tz0 <= 50 C.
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
m.RESULT = m.LOGS / "a2-wall.json"
m.D = "/data/local/tmp/c112"
m.WRAPPER_DEV = m.D + "/cli.sh"
ENV = ("BIN=/data/local/tmp/c111/bin GGML_HEXAGON_C111_Q6_NC_CAP=1024 "
       "GGML_HEXAGON_C111_Q6_LOG=1")
SPEC = "--spec-type draft-dflash2 --spec-draft-n-max 15"
BAND_HIGH = 25.67

m.STATE = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "STARTED", "stages": {}}


def sh(s):
    rc, out = m.sh(s)
    if rc:
        raise RuntimeError(out[:500])
    return out.strip()


def env_probe():
    return sh(
        "date; uptime; cat /proc/uptime; cat /proc/loadavg; "
        "grep -E 'MemAvailable|MemTotal|SwapFree|SwapTotal' /proc/meminfo; "
        "grep pswpout /proc/vmstat; dumpsys battery | head -22; "
        "echo cap0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null); "
        "echo tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null); "
        "for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1"
    )


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196"
    assert sh("getprop ro.serialno") == m.SERIAL
    pre = env_probe()
    (m.LOGS / "c112-a2-wall-pre-env.txt").write_text(pre + "\n", encoding="utf-8")
    m.STATE["pre_env"] = pre
    tz0 = None
    for line in pre.splitlines():
        if line.startswith("tz0 "):
            tz0 = int(line.split()[1])
    m.STATE["pre_env_tz0_mc"] = tz0
    m.save()
    if tz0 is not None and tz0 > 50000:
        m.STATE["status"] = "TZ0_TOO_HOT"
        m.save()
        print("TZ0_TOO_HOT", tz0, flush=True)
        return 0

    for suffix in ["warm0", "warm1", "clean"]:
        tag = "c112-a2-wall-" + suffix
        assert not (m.LOGS / tag).exists(), tag
        x = m.run_cli(tag, True, SPEC, False, extra_env=ENV)
        assert x["rc"] == x["pull_rc"] == x["guarded"] == x["killed"] == 0, x
        assert x["response_sha256"] == m.C103_A2_SHA, x["response_sha256"]
        assert (x["common_acc_tokens"], x["common_gen_tokens"], x["common_gen_drafts"],
                x["common_acc_drafts"]) == (34, 630, 42, 19), x
        assert x["common_mean_len"] == 1.81
        if suffix == "clean":
            ev = x["eval_ms_per_token"]
            ss = x.get("spec_stats") or {}
            cyc = ev * ss.get("mean_acc_len_unrounded")
            m.STATE["clean_eval_ms_per_token"] = ev
            m.STATE["clean_band_ok"] = ev <= BAND_HIGH
            m.STATE["clean_cycle_ms"] = cyc
            m.STATE["clean_D_g_ms"] = ss.get("D_g_ms_per_call")
            m.STATE["clean_C16"] = (cyc - ss["D_g_ms_per_call"]) / m.C103_T
            m.STATE["clean_tps_measured"] = ss.get("mean_acc_len_unrounded") / (cyc / 1000.0)
            m.STATE["status"] = "PASS" if m.STATE["clean_band_ok"] else "BAND_FAIL"
            m.save()
            if not m.STATE["clean_band_ok"]:
                print("BAND_FAIL", ev, flush=True)
                return 0
    m.STATE["status"] = "PASS"
    m.save()
    print("A2_WALL_PASS", m.STATE["clean_eval_ms_per_token"], flush=True)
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
    print("C112_A2_WALL_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
