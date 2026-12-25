#!/usr/bin/env python3
"""W8.4 gate-status snapshot validation for the accepted measurement logs."""
from __future__ import annotations

import json
import re
from pathlib import Path

LOGS = Path(r"D:\llada-w0\logs")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w84-20261226-gate-status-validation.json"
CASES = [
    ("restore_and_preflight", "w84_20261226_0103_restore-preflight-usb.log", "held"),
    ("speed_session_run3", "w84_20261226_0114_session-run3.log", "held"),
    ("restore_screen_after_speed", "w84_20261226_0117_restore-screen.log", "held"),
    ("verbose_session", "w84_20261226_0158_verbose-session-usb.log", "held"),
    ("final_status", "w84_20261226_0200_gate-status-final.log", "free"),
]
RX = re.compile(r"== NPU gate status ([^\n=]+) ==\nlock:\s+([^\n]+)\ntoken:\s+([^\n]+)\nmem:\s+([^\n]+)")


def main():
    out = {"cases": {}, "checks": {}}
    for name, fname, kind in CASES:
        s = (LOGS / fname).read_text(encoding="utf-8", errors="replace")
        snaps = [{"at": m.group(1).strip(), "lock": m.group(2).strip(),
                  "token": m.group(3).strip(), "mem": m.group(4).strip()} for m in RX.finditer(s)]
        if kind == "held":
            ok = len(snaps) >= 2 and all("HELD project=llada" in x["lock"] and "llada" in x["token"] for x in snaps)
        else:
            ok = len(snaps) >= 1 and all("lock:   free" in ("lock:   " + x["lock"]) and "(none)" in x["token"] for x in snaps)
        lost = bool(re.search(r"GATE_LOST|GATE_TIMEOUT", s))
        ok = ok and not lost
        out["cases"][name] = {"log": str(LOGS / fname), "kind": kind, "snapshot_count": len(snaps),
                              "snapshots": snaps, "has_gate_lost_or_timeout": lost, "ok": ok}
        out["checks"][name + "_ok"] = ok
    out["checks"]["all_checks_pass"] = all(out["checks"].values())
    out["checks"]["total_snapshot_count"] = sum(v["snapshot_count"] for v in out["cases"].values())
    out["note"] = "Accepted logs only. speed_session_run3 includes 16 runs: the 12 speed runs and the first verbose attempt that lacked --verbose; the latter is excluded from speed and kernel evidence. The corrected verbose session is a separate gate-held session. restore_and_preflight and verbose_session contain their own chained preflight/restore gate statuses."
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["checks"], indent=2))


if __name__ == "__main__":
    main()
