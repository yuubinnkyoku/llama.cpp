#!/usr/bin/env python3
"""W8: extract and validate gate status snapshots from the accepted run logs."""
from __future__ import annotations

import json
import re
from pathlib import Path

LOGS = Path(r"D:\llada-w0\logs")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w8-20261224-gate-status-validation.json"
CASES = [
    ("preflight", "w8_20261224_1655_preflight-enumerate-after-free.log"),
    ("graphdump", "w8_20261224_1657_graphdump.log"),
    ("sampling_accepted", "w8_20261224_1705_sampling-run-fast.log"),
    ("nosample_control", "w8_20261224_1707_unsampled-control.log"),
    ("restore", "w8_20261224_1708_restore-screen.log"),
    ("final_status", "w8_20261224_1709_gate-status-final.log"),
]
rx = re.compile(r"== NPU gate status ([^\n=]+) ==\nlock:\s+([^\n]+)\ntoken:\s+([^\n]+)\nmem:\s+([^\n]+)")


def main():
    out = {"cases": {}, "checks": {}}
    all_ok = True
    for name, fname in CASES:
        p = LOGS / fname
        s = p.read_text(encoding="utf-8", errors="replace")
        snaps = []
        for m in rx.finditer(s):
            snaps.append({"at": m.group(1).strip(), "lock": m.group(2).strip(),
                          "token": m.group(3).strip(), "mem": m.group(4).strip()})
        if name == "final_status":
            ok = len(snaps) >= 1 and all("free" in x["lock"] and "(none)" in x["token"] for x in snaps)
        else:
            ok = len(snaps) >= 2 and all("HELD project=llada" in x["lock"] and "llada" in x["token"] and "MemAvailable" in x["mem"] for x in snaps)
        ok = ok and not re.search(r"GATE_LOST|GATE_TIMEOUT", s)
        all_ok &= ok
        out["cases"][name] = {"log": str(p), "snapshots": snaps, "snapshot_count": len(snaps),
                              "has_gate_lost_or_timeout": bool(re.search(r"GATE_LOST|GATE_TIMEOUT", s)),
                              "ok": ok}
    out["checks"] = {
        "all_accepted_run_snapshots_held_llada": all_ok,
        "graphdump_snapshot_count": out["cases"]["graphdump"]["snapshot_count"],
        "sampling_accepted_snapshot_count": out["cases"]["sampling_accepted"]["snapshot_count"],
        "control_snapshot_count": out["cases"]["nosample_control"]["snapshot_count"],
        "preflight_snapshot_count": out["cases"]["preflight"]["snapshot_count"],
        "restore_snapshot_count": out["cases"]["restore"]["snapshot_count"],
        "final_status_lock_free_token_none": out["cases"]["final_status"]["ok"],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out["checks"].items()}, indent=2))


if __name__ == "__main__":
    main()
