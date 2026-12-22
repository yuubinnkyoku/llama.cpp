#!/usr/bin/env python3
"""W7 host parity: R=1 selection trajectory must equal the default-off run."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

LOGS = Path(r"D:\llada-w0\logs")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "w7-20261222-host-parity.json"
W2_REF = (
    Path(__file__).resolve().parents[2]
    / "phase02-quality"
    / "evidence"
    / "results"
    / "q6_math32_check.json"
)
REF_HOST_OFF_HASH = "8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6"

OFF = LOGS / "w7_20261222_2305_host-off-q6-math32-raw.json"
R1 = LOGS / "w7_20261222_2310_host-r1-parity-q6-math32.json"
R32 = LOGS / "w7_20261222_2315_host-r32-smoke-q6-math32.json"
IQ4_OFF = LOGS / "w7_20261222_2317_host-off-iq4xs-math32.json"
IQ4_R1 = LOGS / "w7_20261222_2320_host-r1-iq4xs-math32.json"
LOGS_BY_STEM = {
    OFF: OFF.with_suffix(".log"),
    R1: R1.with_suffix(".log"),
    R32: R32.with_suffix(".log"),
    IQ4_R1: IQ4_R1.with_suffix(".log"),
}


def token_hash(d):
    return hashlib.sha256(
        json.dumps(d["output_tokens"][d["n_input"] :], separators=(",", ":")).encode()
    ).hexdigest()


def stats(path):
    text = path.read_text(errors="replace")
    m = re.search(
        r"diffusion prefix-cache stats: R=(\d+) refresh_calls=(\d+) refresh_rows=(\d+) "
        r"refresh_time_ms=([0-9.]+) active_calls=(\d+) active_rows=(\d+) "
        r"active_time_ms=([0-9.]+) graph_reused=(\d+) graph_reallocs_same=(\d+) "
        r"graph_reallocs_diff=(\d+)",
        text,
    )
    if not m:
        return None
    keys = [
        "R",
        "refresh_calls",
        "refresh_rows",
        "refresh_time_ms",
        "active_calls",
        "active_rows",
        "active_time_ms",
        "graph_reused",
        "graph_reallocs_same",
        "graph_reallocs_diff",
    ]
    out = dict(zip(keys, m.groups()))
    for k in ["R", "refresh_calls", "refresh_rows", "active_calls", "active_rows",
              "graph_reused", "graph_reallocs_same", "graph_reallocs_diff"]:
        out[k] = int(out[k])
    for k in ["refresh_time_ms", "active_time_ms"]:
        out[k] = float(out[k])
    return out


def main():
    off = json.loads(OFF.read_text())
    r1 = json.loads(R1.read_text())
    r32 = json.loads(R32.read_text())
    iq4_off = json.loads(IQ4_OFF.read_text())
    iq4_r1 = json.loads(IQ4_R1.read_text())
    w2 = json.loads(W2_REF.read_text()) if W2_REF.exists() else None

    checks = {
        "off_hash_equals_w2_reference": token_hash(off) == REF_HOST_OFF_HASH,
        "r1_hash_equals_w2_reference": token_hash(r1) == REF_HOST_OFF_HASH,
        "r1_output_tokens_equal_off": off["output_tokens"] == r1["output_tokens"],
        "r1_input_tokens_equal_off": off["input_tokens"] == r1["input_tokens"],
        "r1_step_tokens_equal_off": off["step_tokens"] == r1["step_tokens"],
        "r1_greedy_selections_equal_off": off["greedy_selections"] == r1["greedy_selections"],
        "r1_greedy_candidates_equal_off": off["greedy_candidates"] == r1["greedy_candidates"],
        "r1_n_forward_equal_off": off["n_forward"] == r1["n_forward"],
        "iq4_off_hash_equals_reference": token_hash(iq4_off) == REF_HOST_OFF_HASH,
        "iq4_r1_hash_equals_off": token_hash(iq4_r1) == token_hash(iq4_off),
        "iq4_r1_output_tokens_equal_off": iq4_off["output_tokens"] == iq4_r1["output_tokens"],
        "iq4_r1_step_tokens_equal_off": iq4_off["step_tokens"] == iq4_r1["step_tokens"],
        "iq4_r1_greedy_selections_equal_off": iq4_off["greedy_selections"] == iq4_r1["greedy_selections"],
        "iq4_r1_greedy_candidates_equal_off": iq4_off["greedy_candidates"] == iq4_r1["greedy_candidates"],
        "iq4_r1_n_forward_equal_off": iq4_off["n_forward"] == iq4_r1["n_forward"],
    }
    w2_trajectory = {}
    if w2 is not None:
        w2_trajectory = {
            "off_matches_w2_step_tokens": w2["step_tokens"] == off["step_tokens"],
            "off_matches_w2_greedy_selections": w2["greedy_selections"] == off["greedy_selections"],
            "r1_matches_w2_step_tokens": w2["step_tokens"] == r1["step_tokens"],
            "r1_matches_w2_greedy_selections": w2["greedy_selections"] == r1["greedy_selections"],
        }

    s1 = stats(LOGS_BY_STEM[R1])
    s32 = stats(LOGS_BY_STEM[R32])
    s_iq4 = stats(LOGS_BY_STEM[IQ4_R1])
    if s1 is not None:
        checks["r1_all_refresh_9_calls"] = (
            s1["refresh_calls"] == r1["n_forward"] == 9
            and s1["active_calls"] == 0
            and s1["refresh_rows"] == 9 * 64
            and s1["graph_reallocs_diff"] == 0
        )
    if s32 is not None:
        checks["r32_has_active_forward"] = (
            s32["refresh_calls"] == 2 and s32["active_calls"] == 7
            and s32["refresh_rows"] == 2 * 64 and s32["active_rows"] == 7 * 32
            and s32["graph_reallocs_diff"] == 0
        )
    if s_iq4 is not None:
        checks["iq4_r1_all_refresh_9_calls"] = (
            s_iq4["refresh_calls"] == iq4_r1["n_forward"] == 9
            and s_iq4["active_calls"] == 0
            and s_iq4["refresh_rows"] == 9 * 64
            and s_iq4["graph_reallocs_diff"] == 0
        )

    out = {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "w2_trajectory_observations_not_a_w7_criterion": w2_trajectory,
        "host_off": {
            "hash": token_hash(off),
            "n_input": off["n_input"],
            "n_generated": off["n_generated"],
            "n_forward": off["n_forward"],
            "step_count": len(off["step_tokens"]),
            "selection_count": len(off["greedy_selections"]),
        },
        "host_r1": {
            "hash": token_hash(r1),
            "n_input": r1["n_input"],
            "n_forward": r1["n_forward"],
            "step_count": len(r1["step_tokens"]),
            "selection_count": len(r1["greedy_selections"]),
            "stats": s1,
        },
        "host_r32_smoke": {
            "hash": token_hash(r32),
            "n_forward": r32["n_forward"],
            "stats": s32,
            "changed_as_expected": token_hash(r32) != REF_HOST_OFF_HASH,
        },
        "host_iq4xs_off": {
            "hash": token_hash(iq4_off),
            "n_input": iq4_off["n_input"],
            "n_forward": iq4_off["n_forward"],
        },
        "host_iq4xs_r1": {
            "hash": token_hash(iq4_r1),
            "n_input": iq4_r1["n_input"],
            "n_forward": iq4_r1["n_forward"],
            "stats": s_iq4,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
