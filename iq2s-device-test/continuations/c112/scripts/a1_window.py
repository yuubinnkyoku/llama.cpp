"""c112 A1 window runner: env record + C1 clean (warm0, warm1, clean).

Frozen c112 band: SHA/acceptance exact AND ms/token <= 25.67 (upper bound only).
Usage: python a1_window.py <name>   (name = a1 | time | ac)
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

name = sys.argv[1] if len(sys.argv) > 1 else "a1"
prefix = "c112-a1" if name == "a1" else "c112-a1-" + name
state_name = "a1.json" if name == "a1" else "a1-" + name + ".json"

m.LOGS = HERE / "logs"
m.RESULT = m.LOGS / state_name
m.D = "/data/local/tmp/c112"
m.WRAPPER_DEV = m.D + "/cli.sh"
BIN_ENV = "BIN=/data/local/tmp/c109/diag1/bin"
BAND_HIGH = 25.67

m.STATE = {
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "status": "STARTED",
    "serial": m.SERIAL,
    "window": name,
    "stages": {},
}


def sh(s):
    rc, out = m.sh(s)
    if rc:
        raise RuntimeError("adb shell failed: " + out[:500])
    return out.strip()


def env_probe():
    return sh(
        "date; uptime; cat /proc/uptime; cat /proc/loadavg; "
        "grep -E 'MemAvailable|MemTotal|SwapFree|SwapTotal' /proc/meminfo; "
        "grep pswpout /proc/vmstat; dumpsys battery | head -22; "
        "ps -A -o PID,RSS,NAME | sort -nrk2 | head -25; "
        "echo cap0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null); "
        "echo tz0 $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null); "
        "for i in $(seq 0 54); do cat /sys/class/thermal/thermal_zone$i/temp 2>/dev/null; done | sort -n | tail -1"
    )


def main():
    assert os.environ.get("NPU_ADB_SERIAL") == m.ADB_TARGET == "324753221196", (
        os.environ.get("NPU_ADB_SERIAL"), m.ADB_TARGET)
    rc, devices = m.run([m.ADB, "devices", "-l"])
    print(devices.decode("utf-8", "replace"), flush=True)
    assert rc == 0
    assert any(l.split()[:2] == [m.ADB_TARGET, "device"] and "model:NX741J" in l
               for l in devices.decode().splitlines())
    assert sh("getprop ro.serialno") == m.SERIAL
    assert sh("getprop ro.product.model") == "NX741J"

    pre = env_probe()
    (m.LOGS / (prefix + "-pre-env.txt")).write_text(pre + "\n", encoding="utf-8")
    m.STATE["pre_env"] = pre
    m.STATE["pre_env_ac_powered"] = "AC powered: true" in pre
    # cooling gate: tz0 must be <= 50 C at window start
    tz0 = None
    for line in pre.splitlines():
        if line.startswith("tz0 "):
            tz0 = int(line.split()[1])
    m.STATE["pre_env_tz0_mc"] = tz0
    m.save()
    if tz0 is not None and tz0 > 50000:
        print("TZ0_TOO_HOT", tz0, flush=True)
        m.STATE["status"] = "TZ0_TOO_HOT"
        m.save()
        return 0

    files = [m.LFM_DEV, m.DF_DEV, m.PROMPT_DEV]
    assert [l.split()[0] for l in sh("sha256sum " + " ".join(files)).splitlines()] == [
        m.LFM_SHA, m.DF_SHA, m.PROMPT_SHA]
    binpath = "/data/local/tmp/c109/diag1/bin"
    hashes = sh("sha256sum " + binpath + "/*")
    got = {line.split("/")[-1]: line.split()[0] for line in hashes.splitlines() if line.strip()}
    want = json.loads((HERE / "logs" / "binaries.json").read_text())
    assert got == want
    m.STATE["binaries_match"] = True
    m.save()

    sh("mkdir -p " + m.D)
    rc, out = m.adb(["push", str(HERE / "scripts" / "cli.sh"), m.WRAPPER_DEV])
    assert rc == 0, out
    assert m.adb(["shell", "chmod 755 " + m.WRAPPER_DEV])[0] == 0

    for suffix in ["warm0", "warm1", "clean"]:
        tag = prefix + "-" + suffix
        assert not (m.LOGS / tag).exists(), tag
        x = m.run_cli(tag, True, "--spec-type draft-dflash2 --spec-draft-n-max 15", False,
                      extra_env=BIN_ENV)
        assert x["rc"] == x["pull_rc"] == x["guarded"] == x["killed"] == 0, x
        assert x["response_sha256"] == m.C103_A2_SHA, x["response_sha256"]
        assert (x["common_acc_tokens"], x["common_gen_tokens"], x["common_gen_drafts"],
                x["common_acc_drafts"]) == (34, 630, 42, 19), x
        assert x["common_mean_len"] == 1.81, x
        if suffix == "clean":
            post = env_probe()
            (m.LOGS / (prefix + "-post-env.txt")).write_text(post + "\n", encoding="utf-8")
            m.STATE["post_env_ac_powered"] = "AC powered: true" in post
            ev = x["eval_ms_per_token"]
            ss = x.get("spec_stats") or {}
            cyc = ev * ss.get("mean_acc_len_unrounded")
            m.STATE["clean_eval_ms_per_token"] = ev
            m.STATE["clean_band_ok"] = ev <= BAND_HIGH
            m.STATE["clean_cycle_ms"] = cyc
            m.STATE["clean_D_g_ms"] = ss.get("D_g_ms_per_call")
            m.STATE["clean_C16"] = (cyc - ss["D_g_ms_per_call"]) / m.C103_T
            m.STATE["clean_sha_accept_ok"] = True
            m.STATE["status"] = "PASS" if m.STATE["clean_band_ok"] else "BAND_FAIL"
            m.save()
            if not m.STATE["clean_band_ok"]:
                print("BAND_FAIL", ev, flush=True)
                return 0
    m.STATE["status"] = "PASS"
    m.save()
    print("A1_PASS", m.STATE["clean_eval_ms_per_token"], flush=True)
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
    print("C112_A1_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
