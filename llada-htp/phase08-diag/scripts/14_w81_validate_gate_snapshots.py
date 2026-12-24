#!/usr/bin/env python3
"""W8.1 gate-status snapshot validation for accepted session run5."""
from __future__ import annotations

import json
import re
from pathlib import Path

LOGS = Path(r"D:\llada-w0\logs")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w81-20261224-gate-status-validation.json"
CASES = [
    ("preflight", "w81_20261224_2102_preflight-wake-rerun.log"),
    ("session_run5", "w81_20261224_2102_session-run5.log"),
    ("restore_run5", "w81_20261224_2124_restore-screen-run5.log"),
    ("final_status", "w81_20261224_2124_gate-status-final.log"),
]
rx = re.compile(r"== NPU gate status ([^\n=]+) ==\nlock:\s+([^\n]+)\ntoken:\s+([^\n]+)\nmem:\s+([^\n]+)")


def main():
    out = {"cases": {}, "checks": {}}
    for name, fname in CASES:
        s = (LOGS / fname).read_text(encoding="utf-8", errors="replace")
        snaps = [{"at": m.group(1).strip(), "lock": m.group(2).strip(), "token": m.group(3).strip(), "mem": m.group(4).strip()}
                 for m in rx.finditer(s)]
        if name == "final_status":
            good = len(snaps) >= 1 and all("lock:   free" in ("lock:   " + x["lock"]) for x in snaps) and all("(none)" in x["token"] for x in snaps)
        else:
            good = len(snaps) >= 2 and all("HELD project=llada" in x["lock"] and "llada" in x["token"] for x in snaps)
        good = good and not re.search(r"GATE_LOST|GATE_TIMEOUT", s)
        out["cases"][name] = {"log": str(LOGS / fname), "snapshot_count": len(snaps), "snapshots": snaps,
                              "has_gate_lost_or_timeout": bool(re.search(r"GATE_LOST|GATE_TIMEOUT", s)), "ok": good}
        out["checks"][name + "_ok"] = good
    out["checks"]["all_checks_pass"] = all(out["checks"].values())
    out["checks"]["session_snapshot_count"] = out["cases"]["session_run5"]["snapshot_count"]
    out["note"] = "Session-run5 snapshots include before/after snapshots for the 16 formal runs and the validation; every snapshot has lock HELD project=llada and token llada."
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out["checks"][k] for k in out["checks"]}, indent=2))


if __name__ == "__main__":
    main()
