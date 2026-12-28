"""c111 A1: post-reboot environment record and clean-window C1 re-verification.

Run from continuations/c111 under gate with --project c111.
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
m.RESULT = m.LOGS / "a1.json"
m.D = "/data/local/tmp/c111"
m.WRAPPER_DEV = m.D + "/cli.sh"
BIN_ENV = "BIN=/data/local/tmp/c109/diag1/bin"
BAND_LOW = 23.22
BAND_HIGH = 25.67

m.STATE = {
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "status": "STARTED",
    "serial": m.SERIAL,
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
    (m.LOGS / "c111-a1-pre-env.txt").write_text(pre + "\n", encoding="utf-8")
    m.STATE["pre_env"] = pre
    m.STATE["pre_env_uptime"] = float(pre.splitlines()[2].split()[0]) if len(pre.splitlines()) > 2 else None
    m.save()

    files = [m.LFM_DEV, m.DF_DEV, m.PROMPT_DEV]
    assert [l.split()[0] for l in sh("sha256sum " + " ".join(files)).splitlines()] == [
        m.LFM_SHA, m.DF_SHA, m.PROMPT_SHA]
    binpath = "/data/local/tmp/c109/diag1/bin"
    hashes = sh("sha256sum " + binpath + "/*")
    got = {line.split("/")[-1]: line.split()[0] for line in hashes.splitlines() if line.strip()}
    want = json.loads((m.LOGS / "binaries.json").read_text())
    assert got == want, (len(got), len(want), set(got) ^ set(want))
    m.STATE["binaries_match"] = True
    m.STATE["binary_dir"] = binpath
    m.save()

    sh("mkdir -p " + m.D)
    wrapper = HERE / "scripts" / "cli.sh"
    assert wrapper.is_file()
    assert m.adb(["push", str(wrapper), m.WRAPPER_DEV])[0] == 0
    assert m.adb(["shell", "chmod 755 " + m.WRAPPER_DEV])[0] == 0

    for suffix in ["warm0", "warm1", "clean"]:
        name = "c111-a1-" + suffix
        assert not (m.LOGS / name).exists(), name
        x = m.run_cli(name, True, "--spec-type draft-dflash2 --spec-draft-n-max 15", False,
                      extra_env=BIN_ENV)
        assert x["rc"] == x["pull_rc"] == x["guarded"] == x["killed"] == 0, x
        assert x["response_sha256"] == m.C103_A2_SHA, x["response_sha256"]
        assert (x["common_acc_tokens"], x["common_gen_tokens"], x["common_gen_drafts"],
                x["common_acc_drafts"]) == (34, 630, 42, 19), x
        assert x["common_mean_len"] == 1.81, x
        if suffix == "clean":
            ev = x["eval_ms_per_token"]
            m.STATE["clean_eval_ms_per_token"] = ev
            m.STATE["clean_band_ok"] = BAND_LOW <= ev <= BAND_HIGH
            ss = x.get("spec_stats") or {}
            cyc = ev * ss.get("mean_acc_len_unrounded")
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
    print("C111_A1_DONE status=" + str(m.STATE.get("status")), flush=True)
    sys.exit(rc)
